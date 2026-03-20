from typing import Literal, Optional

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, rotate as ndimage_rotate


class ElasticDeformation:
    """Randomly deform an image, mask, and optional label with the same field.

    A smooth displacement field is constructed by drawing uniform noise,
    smoothing it with a Gaussian kernel (controlled by *sigma*), and scaling
    the result by *alpha*.  The same field is applied to every input so that
    spatial correspondence is preserved.

    Image pixels are interpolated with bilinear (order=1) interpolation;
    mask and label pixels use nearest-neighbour (order=0) so that discrete
    class values are not blended.

    Args:
        alpha:  Displacement magnitude in pixels.  Larger values produce
                more extreme warps.
        sigma:  Standard deviation of the Gaussian used to smooth the
                displacement field.  Larger values produce smoother,
                lower-frequency deformations.
        seed:   Optional integer seed for reproducible deformations.
    """

    def __init__(
        self,
        alpha: float = 34.0,
        sigma: float = 4.0,
        seed: Optional[int] = None,
    ) -> None:
        self.alpha = alpha
        self.sigma = sigma
        self._rng = np.random.default_rng(seed)

    def __call__(
        self,
        image: "Image.Image | np.ndarray",
        mask: Image.Image,
        label: Optional[Image.Image] = None,
    ) -> "tuple[Image.Image | np.ndarray, Image.Image, Optional[Image.Image]]":
        rng = self._rng

        # Accept either a PIL image (uint8) or a float32 numpy array
        image_is_pil = isinstance(image, Image.Image)
        img_arr = np.array(image).astype(np.float32) if image_is_pil else image
        mask_arr = np.array(mask)   # H x W, uint8
        h, w = mask_arr.shape

        # Build displacement fields: random uniform noise smoothed by a Gaussian
        dx = gaussian_filter(
            rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32) * self.alpha, self.sigma
        )
        dy = gaussian_filter(
            rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32) * self.alpha, self.sigma
        )

        grid_y, grid_x = np.mgrid[0:h, 0:w]
        map_y = np.clip(grid_y + dy, 0, h - 1)
        map_x = np.clip(grid_x + dx, 0, w - 1)
        coords = [map_y.ravel(), map_x.ravel()]

        # Image: bilinear interpolation per channel; preserve original dtype
        out_img = np.stack(
            [
                map_coordinates(img_arr[..., c], coords, order=1).reshape(h, w)
                for c in range(img_arr.shape[2])
            ],
            axis=-1,
        ).astype(img_arr.dtype)

        # Mask: nearest-neighbour to preserve binary values
        out_mask = (
            map_coordinates(mask_arr.astype(np.float32), coords, order=0)
            .reshape(h, w)
            .astype(np.uint8)
        )

        out_label: Optional[Image.Image] = None
        if label is not None:
            label_arr = np.array(label)
            out_label = Image.fromarray(
                map_coordinates(label_arr.astype(np.float32), coords, order=0)
                .reshape(h, w)
                .astype(np.uint8)
            )

        out_image = Image.fromarray(out_img.astype(np.uint8)) if image_is_pil else out_img
        return out_image, Image.fromarray(out_mask), out_label


class CLAHETransform:
    """Apply CLAHE to a single channel of an RGB PIL image.

    Two modes are supported:

    * ``"lab"`` *(default)* — converts to CIE LAB, applies CLAHE to the L
      channel, then converts back.  Contrast is enhanced without shifting
      colours.
    * ``"green"`` — extracts the green channel, applies CLAHE in-place, and
      writes it back.  Faster and commonly used for retinal fundus images
      where the green channel carries the highest vessel contrast.

    Args:
        clip_limit:     Threshold for contrast limiting.
        tile_grid_size: Size of the grid for histogram equalization.
        channel:        ``"lab"`` or ``"green"``.
    """

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        channel: Literal["lab", "green"] = "lab",
    ) -> None:
        if channel not in ("lab", "green"):
            raise ValueError(f"channel must be 'lab' or 'green', got {channel!r}")
        self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        self.channel = channel

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img)  # H x W x 3, uint8
        if self.channel == "lab":
            lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
            lab[..., 0] = self._clahe.apply(lab[..., 0])
            return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
        else:  # green
            arr = arr.copy()
            arr[..., 1] = self._clahe.apply(arr[..., 1])
            return Image.fromarray(arr)


class SpatialAugment:
    """Random flips and arbitrary-angle rotation applied jointly to image, mask, and label.

    Flips use ``np.flip`` (exact, no interpolation).  Rotation uses
    ``scipy.ndimage.rotate`` with bilinear interpolation (``order=1``) for the
    float32 image and nearest-neighbour (``order=0``) for the binary mask and
    label, preserving discrete values exactly.

    Args:
        hflip:          Enable random horizontal flip (p=0.5).
        vflip:          Enable random vertical flip (p=0.5).
        rotate:         Enable random rotation.
        rotation_range: ``(min_deg, max_deg)`` range from which the rotation
                        angle is sampled uniformly.  Defaults to full
                        ``(-180, 180)``.
        seed:           Optional RNG seed.
    """

    def __init__(
        self,
        hflip: bool = True,
        vflip: bool = True,
        rotate: bool = True,
        rotation_range: tuple[float, float] = (-180.0, 180.0),
        seed: Optional[int] = None,
    ) -> None:
        self.hflip = hflip
        self.vflip = vflip
        self.rotate = rotate
        self.rotation_range = rotation_range
        self._rng = np.random.default_rng(seed)

    def __call__(
        self,
        image: np.ndarray,
        mask: Image.Image,
        label: Optional[Image.Image] = None,
    ) -> tuple[np.ndarray, Image.Image, Optional[Image.Image]]:
        mask_arr = np.array(mask)
        label_arr = np.array(label) if label is not None else None

        if self.hflip and self._rng.random() < 0.5:
            image = np.flip(image, axis=1)
            mask_arr = np.flip(mask_arr, axis=1)
            if label_arr is not None:
                label_arr = np.flip(label_arr, axis=1)

        if self.vflip and self._rng.random() < 0.5:
            image = np.flip(image, axis=0)
            mask_arr = np.flip(mask_arr, axis=0)
            if label_arr is not None:
                label_arr = np.flip(label_arr, axis=0)

        if self.rotate:
            angle = self._rng.uniform(*self.rotation_range)
            # axes=(0, 1) rotates in the H×W plane; reshape=False keeps crop size fixed
            image = ndimage_rotate(image, angle, axes=(0, 1), reshape=False, order=1)
            mask_arr = ndimage_rotate(mask_arr, angle, reshape=False, order=0)
            if label_arr is not None:
                label_arr = ndimage_rotate(label_arr, angle, reshape=False, order=0)

        out_label = (
            Image.fromarray(np.ascontiguousarray(label_arr)) if label_arr is not None else None
        )
        return (
            np.ascontiguousarray(image),
            Image.fromarray(np.ascontiguousarray(mask_arr)),
            out_label,
        )


class FloatColorAugment:
    """Stochastic colour augmentation for z-score normalised float32 images.

    Operates on H×W×C numpy float32 arrays.  Three independent adjustments
    are applied in sequence:

    * **Brightness**: uniform additive shift (in normalised units).
    * **Contrast**: uniform multiplicative scale around zero.
    * **Gamma**: signed power law — ``sign(x) · |x|^γ`` — a nonlinear
      contrast adjustment that preserves the sign of normalised values and
      is well-defined for the full real line.

    Pass ``brightness=0`` / ``contrast=0`` / ``gamma_range=(1.0, 1.0)`` to
    disable individual adjustments.

    Args:
        brightness:  Maximum absolute additive brightness offset.
        contrast:    Maximum contrast scale factor offset (e.g. 0.2 → scale
                     sampled from [0.8, 1.2]).
        gamma_range: ``(min, max)`` exponent range for the signed power law.
        seed:        Optional RNG seed.
    """

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        gamma_range: tuple[float, float] = (0.7, 1.5),
        seed: Optional[int] = None,
    ) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.gamma_range = gamma_range
        self._rng = np.random.default_rng(seed)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.brightness > 0:
            img = img + self._rng.uniform(-self.brightness, self.brightness)
        if self.contrast > 0:
            img = img * self._rng.uniform(1.0 - self.contrast, 1.0 + self.contrast)
        lo, hi = self.gamma_range
        if lo != 1.0 or hi != 1.0:
            gamma = self._rng.uniform(lo, hi)
            img = np.sign(img) * np.power(np.abs(img), gamma)
        return img
