# InspectAI

**Industrial visual inspection | Anomaly detection | CPU-first machine learning**

Detect and localize manufacturing defects using only examples of normal parts. InspectAI learns a compact reference bank of normal image patches, highlights unusual regions and routes suspicious parts for human review.

<p align="center"><img src="assets/preview.jpg" width="840" alt="Actual synthetic scratch example: input, ground truth, anomaly map and overlay"></p>

*Held-out synthetic scratch example. Left to right: input, reference mask, anomaly map and overlay.*

## Full MVTec AD benchmark

<!-- FULL_MVTEC_START -->

The 15-category paired benchmark is configured; results and real-image gallery will appear here only after all category jobs succeed. The verified initial metal_nut experiment is retained below.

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
