"""Patch memory bank, normal-only calibration and safe NPZ persistence."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import NearestNeighbors


def pixels(image, size):
    return np.asarray(image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255


def texture_features(image, size):
    rgb = pixels(image, size)
    gray = rgb.mean(axis=2)
    gy, gx = np.gradient(gray)
    x = np.concatenate([rgb, (gray ** 2)[..., None], np.abs(gx)[..., None], np.abs(gy)[..., None]], axis=2)
    x = gaussian_filter(x, sigma=(2.0, 2.0, 0))
    x = x[4::8, 4::8]
    std = np.sqrt(np.maximum(x[..., 3] - x[..., :3].mean(axis=-1) ** 2, 0))
    return np.concatenate([x[..., :3], std[..., None], x[..., 4:]], axis=-1)


class ResNetFeatures:
    """Frozen ImageNet ResNet-18, pooled layer2/layer3 patch descriptors."""
    def __init__(self, layers="2,3"):
        self.layers = tuple(int(layer) for layer in layers.split(","))
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch = torch
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()

    def __call__(self, image, size):
        import torch.nn.functional as F
        t = self.torch
        x = t.from_numpy(pixels(image, size)).permute(2, 0, 1)[None]
        x = (x - t.tensor([.485, .456, .406])[None, :, None, None]) / t.tensor([.229, .224, .225])[None, :, None, None]
        n = self.net
        with t.inference_mode():
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            features = {}
            for layer in range(1, max(self.layers) + 1):
                x = getattr(n, f"layer{layer}")(x)
                if layer in self.layers:
                    features[layer] = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
            shape = features[self.layers[0]].shape[-2:]
            aligned = [features[layer] if features[layer].shape[-2:] == shape
                       else F.interpolate(features[layer], size=shape, mode="bilinear", align_corners=False)
                       for layer in self.layers]
            return t.cat(aligned, 1)[0].permute(1, 2, 0).numpy()


@dataclass(frozen=True)
class Config:
    backend: str = 'texture'
    size: int = 192
    bank_size: int = 1024
    seed: int = 42
    quantile: float = .95
    layers: str = '2,3'
    top_fraction: float = .01

    def __post_init__(self):
        if self.backend not in ('texture', 'resnet18'):
            raise ValueError('Unknown feature backend')
        if self.layers not in ('1,2,3', '1,2', '2', '2,3', '3') or not 0 <= self.top_fraction <= 1:
            raise ValueError('Invalid feature layers or score fraction')
        if not 64 <= self.size <= 512 or self.size % 8 or self.bank_size < 1 or not 0 < self.quantile < 1:
            raise ValueError('Invalid model configuration')


def patch_score(distances, fraction=.01):
    """Mean of the highest scoring patches; fraction=0 is the maximum."""
    values = np.asarray(distances).ravel()
    if not values.size or not 0 <= fraction <= 1:
        raise ValueError("Invalid patch scores or fraction")
    k = max(1, int(np.ceil(values.size * fraction)))
    return float(np.partition(values, -k)[-k:].mean())


def coreset(x, count, seed):
    """Deterministic approximate greedy k-center on a bounded random pool."""
    rng = np.random.default_rng(seed)
    pool = x[rng.choice(len(x), min(len(x), max(count, 4096)), replace=False)]
    count = min(count, len(pool))
    chosen = np.empty(count, dtype=int)
    distance = np.full(len(pool), np.inf)
    idx = int(rng.integers(len(pool)))
    for i in range(count):
        chosen[i] = idx
        distance = np.minimum(distance, np.sum((pool - pool[idx]) ** 2, axis=1))
        distance[chosen[:i+1]] = -1
        idx = int(np.argmax(distance))
    return pool[chosen]


class Detector:
    def __init__(self, config=Config()):
        self.config = config
        self.extract = texture_features if config.backend == 'texture' else ResNetFeatures(config.layers)
        self.threshold = None
        self.index = None

    def fit(self, images):
        patches = [self.extract(im, self.config.size) for im in images]
        if not patches:
            raise ValueError('At least one normal training image is required')
        x = np.concatenate([p.reshape(-1, p.shape[-1]) for p in patches])
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-3)
        self.bank = coreset((x - self.mean) / self.scale, self.config.bank_size, self.config.seed)
        self._index()
        self.threshold = None
        return self

    def _index(self):
        self.index = NearestNeighbors(n_neighbors=1, algorithm='auto', n_jobs=1).fit(self.bank)

    def distances(self, image):
        if self.index is None:
            raise RuntimeError('Fit or load a detector first')
        p = self.extract(image, self.config.size)
        x = (p.reshape(-1, p.shape[-1]) - self.mean) / self.scale
        d = self.index.kneighbors(x, return_distance=True)[0][:, 0].reshape(p.shape[:2])
        return d

    def predict(self, image):
        d = self.distances(image)
        score = patch_score(d, self.config.top_fraction)
        d = gaussian_filter(d, .65)
        heat = np.asarray(Image.fromarray(d.astype(np.float32)).resize(image.size, Image.Resampling.BILINEAR))
        return score, heat

    def calibrate(self, normal_images):
        scores = [self.predict(im)[0] for im in normal_images]
        if not scores:
            raise ValueError('Normal calibration images required')
        self.threshold = float(np.quantile(scores, self.config.quantile))
        return self.threshold

    def save(self, path):
        if self.threshold is None:
            raise RuntimeError('Calibrate before saving')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            np.savez_compressed(f, bank=self.bank, mean=self.mean, scale=self.scale, threshold=self.threshold, config=json.dumps(vars(self.config)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(Config(**json.loads(str(data['config']))))
            model.bank, model.mean, model.scale = (data[key] for key in ('bank', 'mean', 'scale'))
            model.threshold = float(data['threshold'])
        if model.bank.ndim != 2 or model.mean.shape != (model.bank.shape[1],) or model.scale.shape != model.mean.shape or not np.isfinite(model.bank).all() or not np.isfinite(model.mean).all() or not np.isfinite(model.scale).all() or np.any(model.scale <= 0) or not np.isfinite(model.threshold):
            raise ValueError('Invalid model artifact')
        model._index()
        return model
