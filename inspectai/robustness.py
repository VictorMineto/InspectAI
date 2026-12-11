"""Deterministic image-level acquisition stress tests, not physical recapture."""
import hashlib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CONDITIONS = ("clean", "dark_30", "bright_30", "blur_2", "blur_4",
              "noise_5", "noise_15", "rotate_5", "rotate_15",
              "resolution_half", "resolution_quarter")


def perturb(image, condition, image_id, seed=42):
    """Same input size; rotation expands the canvas before resizing to preserve content.

    Blur radius is expressed in pixels at a 224-pixel short side; noise is
    independent RGB Gaussian noise in 8-bit levels. Rotation includes
    padding/rescaling effects, not a pure pose change.
    """
    image = image.convert("RGB")
    if condition == "clean":
        return image
    if condition in ("dark_30", "bright_30"):
        return ImageEnhance.Brightness(image).enhance(.7 if condition == "dark_30" else 1.3)
    if condition.startswith("blur_"):
        radius = float(condition.split("_")[1]) * min(image.size) / 224
        return image.filter(ImageFilter.GaussianBlur(radius))
    if condition.startswith("noise_"):
        sigma = float(condition.split("_")[1])
        key = hashlib.sha256(f"{seed}/{image_id}/{condition}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8],"little"))
        x = np.asarray(image,dtype=np.float32)
        return Image.fromarray(np.uint8(np.clip(x+rng.normal(0,sigma,x.shape),0,255)))
    if condition.startswith("rotate_"):
        angle = float(condition.split("_")[1])
        x = np.asarray(image)
        border = np.concatenate((x[0],x[-1],x[:,0],x[:,-1]),axis=0)
        fill = tuple(int(v) for v in np.median(border,axis=0))
        return image.rotate(angle,resample=Image.Resampling.BILINEAR,
                            expand=True,fillcolor=fill).resize(image.size,Image.Resampling.BILINEAR)
    if condition in ("resolution_half","resolution_quarter"):
        scale = .5 if condition == "resolution_half" else .25
        size = tuple(max(1,round(v*scale)) for v in image.size)
        return image.resize(size,Image.Resampling.LANCZOS).resize(image.size,Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown condition {condition}")
