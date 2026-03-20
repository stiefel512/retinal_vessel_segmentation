"""Offline preprocessing for DRIVE retinal images.

Applies CLAHE and per-channel z-score normalisation (using only valid FOV
pixels) to every training image and saves the result as a float32 .npy file.

Run once before training:

    python -m utils.preprocess \\
        --data_dir  C:/Users/stief/data/DRIVE \\
        --output_dir data/preprocessed \\
        --config    configs/config.yaml
"""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from data.transforms import CLAHETransform


def zscore_normalize(image: np.ndarray, fov_mask: np.ndarray | None) -> np.ndarray:
    """Z-score normalise each channel using only valid (in-FOV) pixels.

    Args:
        image:    H×W×3 uint8 array.
        fov_mask: H×W uint8 array where non-zero pixels mark the valid retinal
                  region.  Pass None to use all pixels.

    Returns:
        H×W×3 float32 array with per-channel zero mean and unit variance over
        the valid region.
    """
    arr = image.astype(np.float32)
    valid = fov_mask > 0 if fov_mask is not None else np.ones(arr.shape[:2], dtype=bool)
    for c in range(arr.shape[2]):
        ch = arr[..., c]
        mu = ch[valid].mean()
        sigma = ch[valid].std()
        arr[..., c] = (ch - mu) / (sigma + 1e-6)
    return arr


def preprocess_drive(data_dir: Path, output_dir: Path, cfg) -> None:
    """Preprocess all labeled DRIVE training images and save as .npy files.

    Args:
        data_dir:    Root of the DRIVE dataset.
        output_dir:  Directory where preprocessed .npy files are written.
        cfg:         OmegaConf config (root node).
    """
    drive_root = data_dir / "DRIVE" if (data_dir / "DRIVE").is_dir() else data_dir
    training_root = drive_root / "training"
    if not training_root.is_dir():
        raise FileNotFoundError(f"Expected 'training' directory not found under {drive_root}")

    images_dir = training_root / "images"
    fov_dir = training_root / "mask"

    image_files = sorted(images_dir.glob("*.tif"))
    if not image_files:
        raise FileNotFoundError(f"No .tif images found in {images_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    pre_cfg = cfg.preprocessing

    clahe = None
    if pre_cfg.clahe.enabled:
        clahe = CLAHETransform(
            clip_limit=float(pre_cfg.clahe.clip_limit),
            tile_grid_size=tuple(pre_cfg.clahe.tile_grid_size),
            channel=pre_cfg.clahe.channel,
        )

    for img_path in image_files:
        sample_id = img_path.name.split("_")[0]
        fov_path = fov_dir / f"{sample_id}_training_mask.gif"

        image = Image.open(img_path).convert("RGB")
        fov_mask = np.array(Image.open(fov_path).convert("L")) if fov_path.exists() else None

        if clahe is not None:
            image = clahe(image)

        arr = zscore_normalize(np.array(image), fov_mask)

        out_path = output_dir / f"{img_path.stem}.npy"
        np.save(out_path, arr)
        print(f"  {img_path.name} -> {out_path.name}")

    print(f"\nDone. {len(image_files)} files written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess DRIVE images: CLAHE + z-score normalisation"
    )
    parser.add_argument("--data_dir", required=True, help="Root of the DRIVE dataset")
    parser.add_argument("--output_dir", required=True, help="Where to write .npy files")
    parser.add_argument("--config", default="configs/config.yaml", help="OmegaConf config path")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    preprocess_drive(Path(args.data_dir), Path(args.output_dir), cfg)
