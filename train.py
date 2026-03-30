import csv
from pathlib import Path

from omegaconf import OmegaConf

import torch
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score, BinaryStatScores
from tqdm import tqdm

from training.utils import (
    get_device,
    set_seed,
    build_dataloader,
    init_weights,
    build_optimizer,
    build_scheduler,
    get_loss_fn
)

from model.model import build_model

def train_one_epoch(model, loader, optimizer, loss_fn, dice_metric, scaler, device, grad_accum_steps=1, mixed_precision=True):
    """Run one training epoch.

    Returns:
        tuple[float, float]: Mean loss and Dice score for the epoch.
    """
    model.train()
    total_loss = 0.0

    optimizer.zero_grad()
    for i, batch in enumerate(tqdm(loader, desc="Training")):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        masks = batch["mask"].to(device).bool()

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision):
            logits = model(images)
            loss = loss_fn(logits, labels, masks)
        scaler.scale(loss / grad_accum_steps).backward()

        total_loss += loss.item()

        preds = torch.sigmoid(logits)
        dice_metric.update(preds[masks], labels[masks].long())

        is_last_batch = (i + 1 == len(loader))
        if (i + 1) % grad_accum_steps == 0 or is_last_batch:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

    mean_loss = total_loss / len(loader)
    dice = dice_metric.compute().item()
    dice_metric.reset()

    return mean_loss, dice


def validate_one_epoch(model, loader, loss_fn, dice_metric, auroc_metric, auprc_metric, stat_metric, device, mixed_precision=True):
    """Run one validation epoch.

    Returns:
        tuple: mean loss, Dice score, AUROC, AUPRC, sensitivity, specificity.
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            masks = batch["mask"].to(device).bool()

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision):
                logits = model(images)
                loss = loss_fn(logits, labels, masks)
            total_loss += loss.item()

            preds = torch.sigmoid(logits)
            valid_preds = preds[masks]
            valid_labels = labels[masks].long()

            dice_metric.update(valid_preds, valid_labels)
            auroc_metric.update(valid_preds, valid_labels)
            auprc_metric.update(valid_preds, valid_labels)
            stat_metric.update(valid_preds, valid_labels)

    mean_loss = total_loss / len(loader)
    dice = dice_metric.compute().item()
    auroc = auroc_metric.compute().item()
    auprc = auprc_metric.compute().item()

    tp, fp, tn, fn, _ = stat_metric.compute()
    sensitivity = (tp / (tp + fn)).item()
    specificity = (tn / (tn + fp)).item()

    dice_metric.reset()
    auroc_metric.reset()
    auprc_metric.reset()
    stat_metric.reset()

    return mean_loss, dice, auroc, auprc, sensitivity, specificity


def train(cfg: OmegaConf) -> None:
    """Train the network

    Args:
        config (OmegaConf): The configuration
    """
    print("Training Segmentation network.")
    
    # Get the device to train on
    device = get_device()
    print("Using device: ", device)

    # Get the output directory
    out_dir = Path(cfg.experiment.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config_used.yaml")
    print("Saved config to: ", out_dir / "config_used.yaml")

    # Set all the seeds for reproducibility
    set_seed(cfg.experiment.seed)
    print("Set all seeds to: ", cfg.experiment.seed)

    # Build the dataloaders 
    train_loader = build_dataloader(cfg, "train")
    val_loader = build_dataloader(cfg, "val")
    test_loader = build_dataloader(cfg, "test")
    print("Built dataloaders with batch size: ", cfg.training.batch_size)

    # Build the model
    model = build_model(cfg)
    model.apply(init_weights)
    model.to(device)
    print("Built model: ", cfg.model.name)

    # Build the optimizer
    optimizer = build_optimizer(cfg, model)
    print("Built optimizer: ", cfg.optimizer.name)

    # Build the scheduler
    scheduler = build_scheduler(cfg, optimizer)
    print("Built scheduler: ", cfg.scheduler.name)

    # Build the gradient scaler for mixed precision training
    mixed_precision = cfg.training.get("mixed_precision", True)
    scaler = torch.amp.GradScaler(device.type, enabled=mixed_precision)

    # Build the loss function
    loss_fn = get_loss_fn(cfg)
    print("Built loss function: ", cfg.training.loss.name)

    # Build the metrics
    auroc_metric = BinaryAUROC().to(device)
    dice_metric_train = BinaryF1Score(threshold=cfg.metrics.threshold).to(device)
    dice_metric_val = BinaryF1Score(threshold=cfg.metrics.threshold).to(device)
    stat_metric = BinaryStatScores(threshold=cfg.metrics.threshold).to(device)
    auprc_metric = BinaryAveragePrecision().to(device)
    print("Built metrics: AUROC, AUPRC, Dice Score, Stat Scores")

    csv_path = out_dir / "results.csv"
    csv_fields = ["epoch", "lr", "train_loss", "train_dice", "val_loss", "val_dice", "auroc", "auprc", "sensitivity", "specificity"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    best_dice = 0.0
    for epoch in range(cfg.training.max_epochs):
        print(f"Epoch {epoch+1}/{cfg.training.max_epochs}")
        # Train for one epoch
        grad_accum_steps = cfg.training.get("gradient_accumulation_steps", 1)
        train_loss, train_dice = train_one_epoch(model, train_loader, optimizer, loss_fn, dice_metric_train, scaler, device, grad_accum_steps, mixed_precision)

        # Validate for one epoch
        val_loss, val_dice, auroc, auprc, sensitivity, specificity = validate_one_epoch(model, val_loader, loss_fn, dice_metric_val, auroc_metric, auprc_metric, stat_metric, device, mixed_precision)

        # Step the scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Save the best model based on validation Dice score
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            print(f"Saved best model with Dice: {best_dice:.4f}")

        # Print epoch results
        print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}, Sensitivity: {sensitivity:.4f}, Specificity: {specificity:.4f}")
        
        # Log results for this epoch
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow({
                "epoch": epoch + 1,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_dice": train_dice,
                "val_loss": val_loss,
                "val_dice": val_dice,
                "auroc": auroc,
                "auprc": auprc,
                "sensitivity": sensitivity,
                "specificity": specificity,
            })

if __name__ == "__main__":
    # Load the configuration
    cfg = OmegaConf.load("configs/config.yaml")
    print("Loaded config from: configs/config.yaml")

    # Train the model
    train(cfg)