import csv
import math
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence, Union

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from data.transforms import ElasticDeformation, FloatColorAugment, SpatialAugment
from utils.preprocess import zscore_normalize


class RetinalVesselDataset(Dataset):
    """Retinal vessel segmentation dataset.

    In training mode, each call to __getitem__ returns a single random crop
    from a randomly selected image.  The dataset length is
    ``len(image_paths) * crops_per_image``, so every image is visited
    ``crops_per_image`` times per epoch.

    In eval mode, __getitem__ iterates over a deterministic non-overlapping
    grid of crops that collectively covers every pixel of every image. The
    last crop in each row/column is anchored to the image edge so that no
    pixels are skipped, even when the image size is not divisible by
    crop_size.

    Per-sample processing order in ``__getitem__``:

    1. Load image, vessel mask, FOV label (preprocessed ``.npy`` or PIL).
    2. Crop — random for training, deterministic grid for eval.
    3. Flips / rotation (``spatial_augment``) — applied jointly to crop.
    4. Elastic deformation (``elastic_deform``) — applied jointly to crop.
    5. Colour augmentations (``transform``) — applied to float32 image only.
    6. Z-score normalisation — applied last so statistics reflect the final
       augmented pixel values; uses FOV label pixels only when available.

    Args:
        image_paths:     Paths to the RGB fundus images.
        mask_paths:      Paths to the binary vessel segmentation masks.
        label_paths:     Optional paths to FOV masks.  Pass None to omit.
        crop_size:       Side length of the square crops in pixels.
        crops_per_image: Number of random crops drawn from each image per
                         epoch (training only).
        spatial_augment: Optional SpatialAugment applied jointly to image,
                         mask, and label after cropping.
        elastic_deform:  Optional ElasticDeformation applied jointly to image,
                         mask, and label after cropping.
        transform:       Optional callable applied to the float32 numpy image
                         array after spatial augmentations.  Receives and
                         returns an H×W×3 float32 ndarray.
        training:        When True the dataset yields random crops; when False
                         it yields the deterministic covering grid.
    """

    def __init__(
        self,
        image_paths: Sequence[Union[str, Path]],
        mask_paths: Sequence[Union[str, Path]],
        label_paths: Optional[Sequence[Union[str, Path]]],
        crop_size: int = 128,
        crops_per_image: int = 64,
        spatial_augment: Optional[SpatialAugment] = None,
        elastic_deform: Optional[ElasticDeformation] = None,
        transform: Optional[Callable] = None,
        training: bool = True,
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths and mask_paths must have the same length")
        if label_paths is not None and len(label_paths) != len(image_paths):
            raise ValueError("label_paths must have the same length as image_paths")

        self.image_paths = [Path(p) for p in image_paths]
        self.mask_paths = [Path(p) for p in mask_paths]
        self.label_paths = [Path(p) for p in label_paths] if label_paths is not None else None
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.spatial_augment = spatial_augment
        self.elastic_deform = elastic_deform
        self.transform = transform
        self.training = training

        if not training:
            self._crop_index = self._build_crop_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _image_size(self, idx: int) -> tuple[int, int]:
        """Return (width, height) of image at idx without decoding pixels."""
        p = self.image_paths[idx]
        if p.suffix == ".npy":
            h, w = np.load(p, mmap_mode="r").shape[:2]
            return w, h
        with Image.open(p) as img:
            return img.size  # PIL returns (W, H)

    def _build_crop_index(self) -> list[tuple[int, int, int]]:
        """Build a flat list of (image_idx, top, left) for every eval crop."""
        index: list[tuple[int, int, int]] = []
        for img_idx in range(len(self.image_paths)):
            w, h = self._image_size(img_idx)
            n_rows = max(1, math.ceil(h / self.crop_size))
            n_cols = max(1, math.ceil(w / self.crop_size))
            for r in range(n_rows):
                for c in range(n_cols):
                    # Anchor last crop to the image edge so no pixels are missed
                    top = min(r * self.crop_size, max(0, h - self.crop_size))
                    left = min(c * self.crop_size, max(0, w - self.crop_size))
                    index.append((img_idx, top, left))
        return index

    def _load(self, idx: int) -> tuple["np.ndarray | Image.Image", Image.Image, Optional[Image.Image]]:
        p = self.image_paths[idx]
        image: np.ndarray | Image.Image = (
            np.load(p) if p.suffix == ".npy" else Image.open(p).convert("RGB")
        )
        mask = Image.open(self.mask_paths[idx]).convert("L")
        label = (
            Image.open(self.label_paths[idx]).convert("L")
            if self.label_paths is not None
            else None
        )
        return image, mask, label

    def _crop(
        self,
        image: "np.ndarray | Image.Image",
        mask: Image.Image,
        label: Optional[Image.Image],
        top: int,
        left: int,
    ) -> "tuple[np.ndarray | Image.Image, Image.Image, Optional[Image.Image]]":
        if isinstance(image, np.ndarray):
            image = image[top : top + self.crop_size, left : left + self.crop_size]
        else:
            box = (left, top, left + self.crop_size, top + self.crop_size)
            image = image.crop(box)
        box = (left, top, left + self.crop_size, top + self.crop_size)
        return image, mask.crop(box), label.crop(box) if label is not None else None

    def _random_crop(
        self,
        image: "np.ndarray | Image.Image",
        mask: Image.Image,
        label: Optional[Image.Image],
    ) -> "tuple[np.ndarray | Image.Image, Image.Image, Optional[Image.Image]]":
        h, w = image.shape[:2] if isinstance(image, np.ndarray) else (image.size[1], image.size[0])
        top = torch.randint(0, max(1, h - self.crop_size + 1), (1,)).item()
        left = torch.randint(0, max(1, w - self.crop_size + 1), (1,)).item()
        return self._crop(image, mask, label, top, left)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        if self.training:
            return len(self.image_paths) * self.crops_per_image
        return len(self._crop_index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # 1. Load
        if self.training:
            image, mask, label = self._load(idx % len(self.image_paths))
        else:
            img_idx, top, left = self._crop_index[idx]
            image, mask, label = self._load(img_idx)

        # 2. Crop
        if self.training:
            image, mask, label = self._random_crop(image, mask, label)
        else:
            image, mask, label = self._crop(image, mask, label, top, left)

        # 3. Flips / rotation
        if self.spatial_augment is not None:
            image, mask, label = self.spatial_augment(image, mask, label)

        # 4. Elastic deformation
        if self.elastic_deform is not None:
            image, mask, label = self.elastic_deform(image, mask, label)

        # 5. Colour augmentations (float32 ndarray -> float32 ndarray)
        if self.transform is not None:
            image = self.transform(image)

        # 6. Z-score normalisation — must come after all colour augmentations
        fov_mask = np.array(mask)
        image = zscore_normalize(image if isinstance(image, np.ndarray) else np.array(image).astype(np.float32), fov_mask)

        sample: dict[str, torch.Tensor] = {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "mask": to_tensor(mask),
        }
        if label is not None:
            sample["label"] = to_tensor(label)

        return sample


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------

def build_dataset(
    cfg: DictConfig,
    stage: Literal["train", "val", "test"],
    splits_dir: str | Path,
) -> RetinalVesselDataset:
    """Construct a RetinalVesselDataset for the requested stage.

    Reads ``{splits_dir}/{stage}.csv`` and builds the appropriate transform
    pipeline and augmentation settings based on *cfg*:

    * **Preprocessing** (all stages): optional CLAHE and per-image z-score
      normalisation using valid FOV pixels.
    * **Augmentation** (training only): colour jitter, gamma correction,
      elastic deformation — all applied before cropping.
    * **Cropping**: random crops for training, deterministic covering grid
      for val/test.

    Args:
        cfg:        OmegaConf config (root node).
        stage:      One of ``"train"``, ``"val"``, or ``"test"``.
        splits_dir: Directory containing the split CSV files.

    Returns:
        A configured :class:`RetinalVesselDataset` instance.
    """
    csv_path = Path(splits_dir) / f"{stage}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    image_paths, mask_paths, label_paths = [], [], []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            image_paths.append(row["image"])
            mask_paths.append(row["mask"])
            label_paths.append(row["label"])

    is_training = stage == "train"
    aug_cfg = cfg.data.augmentations

    # ------------------------------------------------------------------
    # Colour augmentations on float32 array (training only, before crop)
    # ------------------------------------------------------------------
    transform = None
    if is_training:
        use_jitter = aug_cfg.color_jitter.enabled
        use_gamma = aug_cfg.gamma_correction.enabled
        if use_jitter or use_gamma:
            transform = FloatColorAugment(
                brightness=0.2 if use_jitter else 0.0,
                contrast=0.2 if use_jitter else 0.0,
                gamma_range=(0.7, 1.5) if use_gamma else (1.0, 1.0),
            )

    # ------------------------------------------------------------------
    # Spatial augmentations: flips + rotation (training only)
    # ------------------------------------------------------------------
    spatial_augment = None
    if is_training:
        use_hflip = aug_cfg.horizontal_flip.enabled
        use_vflip = aug_cfg.vertical_flip.enabled
        use_rotate = aug_cfg.rotations.enabled
        if use_hflip or use_vflip or use_rotate:
            rotation_range = tuple(aug_cfg.rotations.get("range", [-180.0, 180.0]))
            spatial_augment = SpatialAugment(
                hflip=use_hflip,
                vflip=use_vflip,
                rotate=use_rotate,
                rotation_range=rotation_range,
            )

    # ------------------------------------------------------------------
    # Elastic deformation (training only)
    # ------------------------------------------------------------------
    elastic_deform = None
    if is_training and aug_cfg.elastic_deformation.enabled:
        elastic_deform = ElasticDeformation()

    crop_size = cfg.data.crop_size[0]  # square crop
    crops_per_image = int(cfg.training.get("crops_per_image", 64))

    return RetinalVesselDataset(
        image_paths=image_paths,
        mask_paths=mask_paths,
        label_paths=label_paths,
        crop_size=crop_size,
        crops_per_image=crops_per_image,
        spatial_augment=spatial_augment,
        elastic_deform=elastic_deform,
        transform=transform,
        training=is_training,
    )
