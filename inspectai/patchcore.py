"""CPU-oriented PatchCore implementation (Roth et al., CVPR 2022).

Locally aggregated layer2/3 patches, projected greedy coreset, exact
Euclidean search and paper-style image-score reweighting.
"""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from sklearn.neighbors import NearestNeighbors
from .model import pixels


@dataclass(frozen=True)
class PatchCoreConfig:
    size: int = 224
    bank_size: int = 2048
    candidate_size: int = 16384
    embedding_dim: int = 1024
    projection_dim: int = 128
    neighbours: int = 9
    seed: int = 42
    backbone: str = 'wide_resnet50_2'

    def __post_init__(self):
        if not (64 <= self.size <= 512 and self.size % 8 == 0):
            raise ValueError("Invalid input size")
        if not (2 <= self.neighbours <= self.bank_size <= self.candidate_size):
            raise ValueError("Invalid bank or neighbourhood size")
        if self.backbone not in ("wide_resnet50_2", "resnet18"):
            raise ValueError("Invalid backbone")
        if self.embedding_dim < 1 or self.projection_dim < 1:
            raise ValueError("Invalid embedding dimensions")


class PatchEmbedding:
    def __init__(self, config):
        import torch
        from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights, resnet18, ResNet18_Weights
        self.torch = torch
        self.config = config
        if config.backbone == "resnet18":
            self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        else:
            self.net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()

    def __call__(self, image):
        import torch.nn.functional as F
        t, n = self.torch, self.net
        x = t.from_numpy(pixels(image, self.config.size)).permute(2, 0, 1)[None]
        x = (x - t.tensor([.485, .456, .406])[None, :, None, None]) / t.tensor([.229, .224, .225])[None, :, None, None]
        with t.inference_mode():
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            a = n.layer2(n.layer1(x))
            b = n.layer3(a)
            embeddings = []
            for feature in (a, b):
                h, w = feature.shape[-2:]
                # 3x3 neighbourhood for each patch, then deterministic pooling.
                patches = F.unfold(feature, 3, padding=1).transpose(1, 2)
                pooled = F.adaptive_avg_pool1d(
                    patches.reshape(-1, 1, patches.shape[-1]),
                    self.config.embedding_dim)
                pooled = pooled.reshape(1, h, w, -1).permute(0, 3, 1, 2)
                if (h, w) != a.shape[-2:]:
                    pooled = F.interpolate(pooled, size=a.shape[-2:],
                                           mode="bilinear", align_corners=False)
                embeddings.append(pooled)
            merged = t.cat(embeddings, dim=1).permute(0, 2, 3, 1)
            h, w = merged.shape[1:3]
            merged = F.adaptive_avg_pool1d(
                merged.reshape(-1, 1, merged.shape[-1]), self.config.embedding_dim)
            return merged.reshape(h, w, self.config.embedding_dim).numpy()


def projected_coreset(pool, count, dim=128, seed=42):
    """Approximate k-center over a bounded candidate pool, no NxN matrix."""
    if pool.ndim != 2 or not 1 <= count <= len(pool):
        raise ValueError("Invalid candidate pool")
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((pool.shape[1], dim), dtype=np.float32) / np.float32(np.sqrt(dim))
    x = np.ascontiguousarray(pool @ projection)
    norms = np.einsum("ij,ij->i", x, x)
    nearest = np.full(len(x), np.inf)
    selected = np.empty(count, dtype=int)
    idx = int(rng.integers(len(x)))
    for i in range(count):
        selected[i] = idx
        dist = np.maximum(norms + norms[idx] - 2 * (x @ x[idx]), 0)
        nearest = np.minimum(nearest, dist)
        nearest[selected[:i + 1]] = -1
        idx = int(np.argmax(nearest))
    return selected


def reweighted_score(raw, support_distances, nearest_position=0):
    """Paper Eq. 7: maximum distance scaled by local support density."""
    distances = np.asarray(support_distances, dtype=np.float64)
    if distances.ndim != 1 or len(distances) < 2:
        raise ValueError("At least two support vectors required")
    return float(raw * (1 - softmax(distances)[nearest_position]))


class PatchCore:
    def __init__(self, config=PatchCoreConfig(), extractor=None):
        self.config = config
        self.extract = extractor if extractor is not None else PatchEmbedding(config)
        self.bank = self.index = None

    def fit(self, images, *, count):
        """Stream a uniform sample of all training patch locations."""
        if count < 1:
            raise ValueError("Empty training split")
        rng = np.random.default_rng(self.config.seed)
        n_patches = None
        seen = 0
        for i, image in enumerate(images):
            x = self.extract(image)
            flat = x.reshape(-1, x.shape[-1])
            if i == 0:
                n_patches = len(flat)
                total = count * n_patches
                n = min(total, self.config.candidate_size)
                indices = rng.choice(total, n, replace=False)
                order = np.argsort(indices)
                ordered = indices[order]
                pool = np.empty((n, flat.shape[1]), dtype=np.float32)
            if i >= count or len(flat) != n_patches:
                raise ValueError("Inconsistent training split or patch grid")
            lo, hi = np.searchsorted(ordered, [i*n_patches, (i+1)*n_patches])
            pool[order[lo:hi]] = flat[ordered[lo:hi] - i*n_patches]
            seen += 1
        if seen != count:
            raise ValueError("Training count does not match images")
        k = min(self.config.bank_size, len(pool))
        if k < self.config.neighbours:
            raise ValueError("Too few patches")
        indices = projected_coreset(pool, k, self.config.projection_dim, self.config.seed)
        self.bank = pool[indices]
        self.index = NearestNeighbors(algorithm="brute", metric="euclidean", n_jobs=1).fit(self.bank)
        return self

    def predict(self, image):
        if self.index is None:
            raise RuntimeError("Fit PatchCore first")
        features = self.extract(image)
        flat = features.reshape(-1, features.shape[-1])
        d, nearest = self.index.kneighbors(flat, n_neighbors=1)
        d = d[:, 0]
        worst = int(np.argmax(d))
        anchor = int(nearest[worst, 0])
        support = self.index.kneighbors(self.bank[anchor:anchor+1],
                                        n_neighbors=self.config.neighbours,
                                        return_distance=False)[0]
        # Include the anchor explicitly, including in the case of tied vectors.
        support = np.concatenate(([anchor], support[support != anchor]))[:self.config.neighbours]
        support_d = np.linalg.norm(self.bank[support] - flat[worst], axis=1)
        score = reweighted_score(float(d[worst]), support_d)
        heat = d.reshape(features.shape[:2]).astype(np.float32)
        heat = np.asarray(Image.fromarray(heat).resize(image.size, Image.Resampling.BILINEAR))
        return score, gaussian_filter(heat, 4.)
