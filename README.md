# InspectAI

**Industrial visual inspection | Anomaly detection | CPU-first machine learning**

Detect and localize manufacturing defects using only examples of normal parts. InspectAI learns a compact reference bank of normal image patches, highlights unusual regions and routes suspicious parts for human review.

<p align="center"><img src="assets/preview.jpg" width="840" alt="Actual synthetic scratch example: input, ground truth, anomaly map and overlay"></p>

*Held-out synthetic scratch example. Left to right: input, reference mask, anomaly map and overlay.*

## Full MVTec AD benchmark

<!-- FULL_MVTEC_START -->

**1,725 official test images across all 15 categories.** 2,908 normal fitting images and 721 independent normal calibration images.

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU latency* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 73.07% | 86.69% | 30.39% | 88.00% | 41.30% | 50.54% | 10.38 ms |
| Frozen ResNet-18 | 86.44% | 94.45% | 39.62% | 92.98% | 69.80% | 76.33% | 26.10 ms |

ResNet-18 vs texture: **+13.37 pp** image AUROC and **+9.23 pp** pixel AP.

*Unweighted mean across categories of each category's median CPU inference time. Other metrics are unweighted category means; timings come from separate runners and exclude I/O and overlays.*

### Category-level comparison

| Category | Test n | Image AUROC (texture / deep) | Pixel AUROC (texture / deep) | Pixel AP (texture / deep) | F1 (texture / deep) |
|---|---:|---:|---:|---:|---:|
| bottle | 83 | 71.59% / 98.73% | 81.54% / 96.87% | 28.84% / 53.63% | 60.00% / 97.60% |
| cable | 150 | 54.74% / 88.19% | 65.10% / 96.57% | 6.59% / 48.64% | 30.51% / 80.98% |
| capsule | 132 | 64.94% / 79.58% | 93.27% / 97.55% | 13.17% / 28.46% | 38.85% / 54.55% |
| carpet | 117 | 57.06% / 91.77% | 81.85% / 97.88% | 30.61% / 51.17% | 58.16% / 89.94% |
| grid | 78 | 78.36% / 43.69% | 70.02% / 75.19% | 8.15% / 2.33% | 19.05% / 18.75% |
| hazelnut | 110 | 93.32% / 99.07% | 97.33% / 98.49% | 52.52% / 56.76% | 76.11% / 94.74% |
| leather | 124 | 89.33% / 99.80% | 98.53% / 97.33% | 45.62% / 17.72% | 85.71% / 97.35% |
| metal_nut | 115 | 30.89% / 98.19% | 87.64% / 97.36% | 37.23% / 74.60% | 9.90% / 96.17% |
| pill | 167 | 67.38% / 83.69% | 92.33% / 97.77% | 47.78% / 71.96% | 36.05% / 77.45% |
| screw | 160 | 78.73% / 63.07% | 94.76% / 95.80% | 3.67% / 5.32% | 4.92% / 26.76% |
| tile | 117 | 98.20% / 92.71% | 92.71% / 91.56% | 59.75% / 38.03% | 91.61% / 92.02% |
| toothbrush | 42 | 86.39% / 88.89% | 96.47% / 98.24% | 32.41% / 50.74% | 76.00% / 86.21% |
| transistor | 100 | 42.29% / 86.38% | 64.75% / 95.47% | 11.93% / 52.18% | 20.00% / 67.65% |
| wood | 79 | 99.56% / 97.19% | 92.59% / 88.59% | 54.48% / 25.47% | 89.91% / 94.92% |
| zipper | 151 | 83.30% / 85.61% | 91.42% / 92.14% | 23.09% / 17.30% | 61.27% / 69.84% |

[Raw metrics, dataset hashes and runtime versions](assets/mvtec_full/metrics.json) · [CSV](assets/mvtec_full/per_category.csv)

### Defect localization on real images

One fixed test example per category: first anomalous image in sorted path order, selected independently of model performance. Left to right: original input, reference mask, classical overlay, ResNet-18 overlay. Heat intensity is scaled by each model's 99th percentile of normal calibration pixels (0–2×); this is not a segmentation threshold. PASS/REVIEW uses the separately calibrated image threshold.

<img src="assets/mvtec_full/gallery_1.jpg" width="100%" alt="Bottle, cable, capsule, carpet and grid comparison">

<details><summary>Show remaining 10 categories</summary>

<img src="assets/mvtec_full/gallery_2.jpg" width="100%" alt="Hazelnut, leather, metal nut, pill and screw comparison">

<img src="assets/mvtec_full/gallery_3.jpg" width="100%" alt="Tile, toothbrush, transistor, wood and zipper comparison">

</details>

Images and masks: **MVTec Software GmbH**, [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), Bergmann et al. (CVPR 2019). Resized, annotated and combined with computed overlays by InspectAI. Gallery images are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research/education only; no endorsement implied. [Gallery attribution](assets/mvtec_full/ATTRIBUTION.md).

<!-- FULL_MVTEC_END -->

[Full benchmark workflow](https://github.com/VictorMineto/InspectAI/actions/workflows/mvtec_full.yml)

## Initial real industrial benchmark: MVTec AD

<!-- REAL_BENCHMARK_START -->

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 0.3089 | 0.8764 | 0.3723 | 0.6250 | 0.0538 | 0.0990 | 7.79 |
| Frozen ResNet-18 | 0.9819 | 0.9736 | 0.7460 | 0.9778 | 0.9462 | 0.9617 | 26.10 |

ResNet-18 minus texture: **+67.30 pp** image AUROC; **+37.37 pp** pixel AP. CPU latency ratio: **3.35x**.

Both models: 176 normal fitting images, 44 separate normal calibration images, 115 official test images (22 normal / 93 defective). Identical 192×192 inputs, patch budget 1024, seed 42, normal-only 95th-percentile calibration; timings exclude I/O and overlay rendering.

Dataset: MVTec AD, metal_nut (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0). Research benchmark only. [Full metrics and provenance](assets/mvtec/metrics.json).

<!-- REAL_BENCHMARK_END -->

## Synthetic sanity check

A reproducible, offline benchmark uses procedurally generated circuit boards with scratches, stains and missing components. The fitted model never sees defective images.

| Metric | Held-out synthetic test |
|---|---:|
| Image AUROC | 1.000 |
| Pixel AUROC | 0.9989 |
| Pixel average precision | 0.9137 |
| Defect recall | 36 / 36 |
| Normal parts correctly passed | 11 / 12 |
| Image F1 | 0.9863 |
| Median CPU inference | 5.2 ms |

24 normal fitting images, 20 distinct normal calibration images and 48 independent-seed test images. Timing excludes decoding, visualization and network overhead. [Raw metrics](assets/metrics.json).

**Scope:** these are measured results on synthetic, aligned parts using the texture backend, not real factory data or MVTec AD results. Real-data results are reported separately above, only after successful execution.

## Method

```mermaid
flowchart LR
    A[Normal images] --> B[Patch descriptors]
    B --> C[Standardize + greedy coreset]
    C --> D[(Normal memory bank)]
    E[Inspection image] --> F[Patch descriptors]
    F --> G[Nearest-neighbor distances]
    D --> G
    G --> H[Anomaly heatmap]
    G --> I[Top 1% score]
    I --> J[PASS or REVIEW]
```

- **Texture baseline:** local RGB means, intensity variation and gradient magnitude components. No GPU or downloaded weights.
- **Deep backend:** frozen ImageNet ResNet-18, pooled and aligned layer 2 and layer 3 features.
- **PatchCore-inspired retrieval:** approximate greedy k-center coreset, Euclidean nearest-neighbor distance and spatial smoothing. This is a lightweight variant, not an exact reproduction of the original PatchCore paper.
- **Calibration:** 95th percentile of held-out normal image scores; no threshold tuning on test defects.

## Run locally

Python 3.10 or 3.11 recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m inspectai.evaluate
python -m scripts.demo_samples
python -m uvicorn inspectai.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and upload one of the files in `runs/samples/`. The model, metrics and four-panel test visualization are generated in `runs/demo/`. Interactive API documentation is available at `/docs`.

## Real-data benchmark

For the full comparison, use the [15-category workflow](.github/workflows/mvtec_full.yml), which downloads a pinned dataset mirror, validates official counts, evaluates both models and publishes the macro averages, per-category table and attributed galleries. To reproduce a single category locally using the original layout:

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.benchmark_mvtec --root data/mvtec --category bottle --output results/bottle
```

The galleries are derived from MVTec images under CC BY-NC-SA 4.0, with attribution; they are not cleared for commercial use. No full dataset is included in this repository.


Download a category of [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) under its official terms. Extract the original category layout, including `train/good`, `test` and `ground_truth`.

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.compare_mvtec --root data/mvtec --update-readme
```

Use a category-specific model. ImageNet weights are downloaded on first use; no full dataset or proprietary images are redistributed. The comparison command evaluates both backends and writes JSON, a Markdown table and an optional README update. The GitHub Actions benchmark uses a pinned [metal_nut mirror](https://huggingface.co/datasets/MSherbinii/mvtec-ad-metal-nut/tree/8db7371c35a94709cbb3e69ac69f80d2716e2f8a) under the original MVTec non-commercial terms. Evaluation uses the official test split, and reserves 20% of the normal training images for calibration.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Seven local tests cover reproducibility, synthetic splits, evaluation, model serialization, validation, API behavior and the MVTec directory format.

## Limitations

This is a research/engineering prototype, not a validated production inspection system. Alignment, lighting changes, product variation and subtle real defects require dedicated validation. Scores are distances, not probabilities. A global memory bank can miss spatial rearrangements. The calibration quantile is not a guaranteed false-positive rate. Image-level AUROC alone is insufficient to assess localization.

## References

- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022.
- Bergmann et al., [MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/company/research/datasets/mvtec-ad), CVPR 2019.

[Technical notes](docs/methodology.md)
