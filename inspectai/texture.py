"""Local multi-scale texture reference without pretrained weights."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .model import pixels


def multiscale_texture(image, size):
    rgb = pixels(image, size)
    gray = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    features = [gaussian_filter(rgb, (2., 2., 0))]
    for sigma in (1., 2., 4.):
        smooth = gaussian_filter(gray, sigma)
        dy = gaussian_filter(gray, sigma, order=(1, 0))
        dx = gaussian_filter(gray, sigma, order=(0, 1))
        var = np.maximum(gaussian_filter(gray**2, sigma) - smooth**2, 0)
        lap = gaussian_filter(gray, sigma, order=(2, 0)) + gaussian_filter(gray, sigma, order=(0, 2))
        features.append(np.stack([smooth, np.sqrt(var),
                                  gaussian_filter(np.abs(dx), sigma),
                                  gaussian_filter(np.abs(dy), sigma),
                                  gaussian_filter(np.abs(lap), sigma)], axis=-1))
    return np.concatenate(features, axis=-1)[2::4, 2::4].astype(np.float32)
