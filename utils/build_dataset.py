import csv
import random
from pathlib import Path


def build_drive_splits(
    data_dir: str | Path,
    output_dir: str | Path,
    train_factor: float = 0.7,
    val_factor: float = 0.15,
    test_factor: float = 0.15,
    seed: int = 42,
    preprocessed_dir: str | Path | None = None,
) -> None:
    """Scan a DRIVE dataset directory and write train/val/test CSV splits.

    Only the 20 labeled samples from the ``training/`` sub-tree are used,
    since the ``test/`` sub-tree has no vessel-segmentation ground truth.

    Each output CSV has three columns:
        image  — path to the preprocessed .npy file (if ``preprocessed_dir``
                 is given) or the original .tif image.
        mask   — path to the field-of-view mask (.gif)
        label  — path to the vessel segmentation ground truth (.gif)

    Args:
        data_dir:         Root of the DRIVE dataset (the folder that contains
                          the inner ``DRIVE/`` directory, or the inner
                          ``DRIVE/`` directory itself — both are accepted).
        output_dir:       Directory where ``train.csv``, ``val.csv``, and
                          ``test.csv`` will be written.  Created if absent.
        train_factor:     Fraction of samples assigned to the training split.
        val_factor:       Fraction of samples assigned to the validation split.
        test_factor:      Fraction of samples assigned to the test split.
        seed:             Random seed used for shuffling.
        preprocessed_dir: Directory containing preprocessed ``.npy`` files
                          produced by ``utils/preprocess.py``.  When provided,
                          the ``image`` column points to these files instead of
                          the original ``.tif`` images.

    Raises:
        FileNotFoundError: If expected DRIVE sub-directories or preprocessed
                           files cannot be found.
        ValueError:        If the split factors do not sum to a positive value,
                           or if any factor is negative.
    """
    if any(f < 0 for f in (train_factor, val_factor, test_factor)):
        raise ValueError("Split factors must be non-negative.")
    total = train_factor + val_factor + test_factor
    if total <= 0:
        raise ValueError("Split factors must sum to a positive value.")

    data_dir = Path(data_dir)
    preprocessed_dir = Path(preprocessed_dir) if preprocessed_dir is not None else None

    # Accept both  .../DRIVE  and  .../DRIVE/DRIVE  as the root
    drive_root = data_dir / "DRIVE" if (data_dir / "DRIVE").is_dir() else data_dir
    training_root = drive_root / "training"
    if not training_root.is_dir():
        raise FileNotFoundError(f"Expected 'training' directory not found under {drive_root}")

    images_dir = training_root / "images"
    masks_dir = training_root / "mask"
    labels_dir = training_root / "1st_manual"

    # Collect all labeled samples, sorted for a stable baseline ordering
    image_files = sorted(images_dir.glob("*.tif"))
    if not image_files:
        raise FileNotFoundError(f"No .tif images found in {images_dir}")

    samples = []
    for img_path in image_files:
        # e.g. 21_training.tif → sample_id = "21"
        sample_id = img_path.name.split("_")[0]
        mask_path = masks_dir / f"{sample_id}_training_mask.gif"
        label_path = labels_dir / f"{sample_id}_manual1.gif"

        if not mask_path.exists():
            raise FileNotFoundError(f"Vessel mask not found: {mask_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"FOV label not found: {label_path}")

        if preprocessed_dir is not None:
            npy_path = preprocessed_dir / f"{img_path.stem}.npy"
            if not npy_path.exists():
                raise FileNotFoundError(
                    f"Preprocessed file not found: {npy_path}. "
                    "Run utils/preprocess.py first."
                )
            image_entry = str(npy_path)
        else:
            image_entry = str(img_path)

        samples.append((image_entry, str(mask_path), str(label_path)))

    # Shuffle with fixed seed for reproducibility
    rng = random.Random(seed)
    rng.shuffle(samples)

    # Compute split boundaries
    n = len(samples)
    n_train = round(n * train_factor / total)
    n_val = round(n * val_factor / total)
    # Give any rounding remainder to test
    n_test = n - n_train - n_val

    splits = {
        "train": samples[:n_train],
        "val": samples[n_train : n_train + n_val],
        "test": samples[n_train + n_val :],
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_samples in splits.items():
        csv_path = output_dir / f"{split_name}.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "mask", "label"])
            writer.writeheader()
            for img, mask, label in split_samples:
                writer.writerow({"image": img, "mask": mask, "label": label})
        print(f"Wrote {len(split_samples):>3} samples -> {csv_path}")
