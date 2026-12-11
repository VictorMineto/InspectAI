# Architecture comparison

The first ablation showed that a lower threshold was not a sufficient improvement. This experiment compares three frozen, normal-only representations.

| Method | Representation | Image score |
|---|---|---|
| ResNet-18 baseline | 192 px, layers 2/3, standardized patches, 1,024 vectors | Mean top 1% |
| Multiscale texture | 224 px, RGB plus local mean, variance, gradient and Laplacian statistics at three scales, 2,048 vectors | Mean top 1% |
| PatchCore CPU | 224 px, ImageNet Wide ResNet-50-2 layers 2/3, 3x3 neighborhoods, 1,024-dimensional pooled embeddings, 2,048 vectors | Maximum nearest-neighbor distance with paper-style support reweighting |

PatchCore follows Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022. See also the [authors' implementation](https://github.com/amazon-science/patchcore-inspection). This independent CPU-oriented implementation uses square resizing rather than the published resize/center crop, a uniform candidate pool capped at 16,384, Gaussian random projection to 128 dimensions for greedy k-center, exact Euclidean search in the original embedding space and nine support vectors for the image score. It uses bilinear upsampling followed by Gaussian smoothing (sigma 4 original pixels). It is **not** an exact reproduction of the published benchmark or the authors' software; the CPU budget, input transform, sampling and scoring implementation differ. No published AUROC is substituted for measured results.

## Protocol

All models use the same original 80/20 normal fit/calibration split (seed 42). Thresholds are set at each model's normal calibration 95th percentile, fixed before scoring test images. The three configurations are specified without selecting on the new comparison outputs. Report the full official test and a separately identified retrospective holdout subset from stage 1. Both subsets have already been examined; neither is an independent blind test. This is exploratory model development, not evidence of production generalization.

Metrics: image AUROC/AP, recall and false-positive rate at the fixed threshold, pixel AUROC/AP on a shared 256x256 grid, median and 95th-percentile CPU prediction latency (feature extraction, search and map generation; no image I/O), bank bytes, fit time and recall by defect type. The empirical maximum recall at FPR <= 10% is an oracle ROC diagnostic only, never a deployed threshold. Map examples are the first image of each defect type by sorted path; the displayed scale is normal calibration pixel Q99 for each model, not normalized on the defective image.

The comparison changes several architecture factors together. Any improvement cannot be attributed solely to the backbone. Foreground alignment and local crop experiments for screws remain future work; the multiscale texture variant specifically tests a local representation without pretrained semantics.

## Reproduce

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.architecture_benchmark --root data/mvtec --category metal_nut --output runs/architecture/metal_nut
python -m scripts.architecture_benchmark --root data/mvtec --category screw --output runs/architecture/screw
python -m scripts.architecture_benchmark --root data/mvtec --category grid --output runs/architecture/grid
```

The workflow runs each category separately on CPU, verifies unit tests and publishes reports only after all three runs succeed. MVTec AD is licensed CC BY-NC-SA 4.0. Pretrained weights are downloaded on first use. The original deployed detector/API is unchanged until the new models have been evaluated. The full 15-category comparison and an independent external validation are not part of this initial stage.

[Measured results and status](../assets/architecture/README.md).
