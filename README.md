# InspectAI

**Which metal nuts should a quality inspector review?** InspectAI compares each image with examples of normal parts and marks unusual regions for inspection. This independent engineering case study evaluates two ways of describing the same image patches on real photographs from MVTec AD.

![Metal nut, annotated defect and model heatmaps](assets/metal_nut/comparison.jpg)

*First defective test image in sorted order. The white mask marks the annotated defect. Each overlay shows distances relative to its own model’s normal calibration data. Image and mask by MVTec Software GmbH, adapted under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

## What the inspection team would see

| Outcome on the same 115 test images | Texture features | Frozen ResNet-18 |
|---|---:|---:|
| Defective parts sent for review | 5 of 93 | **88 of 93** |
| Defective parts allowed through | 88 | **5** |
| Normal parts sent for review | 3 of 22 | **2 of 22** |

**Pilot decision.** Advance the frozen network to a shadow trial alongside existing inspection. The five missed defects need a severity review. Only 22 normal test images underpin the false-alarm estimate. The next measurement should be the number of alerts an inspector can handle on consecutive production lots.

[Error breakdown, uncertainty and workload scenario](assets/metal_nut/review.md) · [Per-image scores](assets/metal_nut/predictions.csv)

## How the comparison works

1. **Define the decision.** An image above a threshold goes to human review. A heatmap suggests where to look.
2. **Fit on conforming parts.** Build a bank of normal patch descriptors from 176 images. The baseline uses colour, gradients and local variation. The alternative extracts features using a frozen ImageNet ResNet-18.
3. **Choose the threshold before testing.** Use the 95th percentile of each model’s scores on 44 separate normal images. Both runs share the split, image resolution, patch budget and image scoring rule.
4. **Open the official test set.** Count missed defects and false alerts at the fixed threshold. Pixel average precision checks whether high-scoring regions overlap the supplied masks. Time inference on CPU after warm-up.

### Reference measurements

<!-- REAL_BENCHMARK_START -->

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 0.3089 | 0.8764 | 0.3723 | 0.6250 | 0.0538 | 0.0990 | 7.79 |
| Frozen ResNet-18 | 0.9819 | 0.9736 | 0.7460 | 0.9778 | 0.9462 | 0.9617 | 26.10 |

ResNet-18 minus texture: **+67.30 pp** image AUROC; **+37.37 pp** pixel AP. CPU latency ratio: **3.35x**.

Both models: 176 normal fitting images, 44 separate normal calibration images, 115 official test images (22 normal / 93 defective). Identical 192×192 inputs, patch budget 1024, seed 42, normal-only 95th-percentile calibration; timings exclude I/O and overlay rendering.

Dataset: MVTec AD, metal_nut (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0). Research benchmark only. [Full metrics and provenance](assets/mvtec/metrics.json).

<!-- REAL_BENCHMARK_END -->

### Other product categories

<!-- FULL_MVTEC_START -->

**1,725 official test images across all 15 categories.** 2,908 normal fitting images and 721 independent normal calibration images.

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU latency* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 73.07% | 86.69% | 30.39% | 88.00% | 41.30% | 50.54% | 10.38 ms |
| Frozen ResNet-18 | 86.44% | 94.45% | 39.62% | 92.98% | 69.80% | 76.33% | 26.10 ms |

ResNet-18 vs texture: **+13.37 pp** image AUROC and **+9.23 pp** pixel AP.

*Unweighted mean across categories of each category's median CPU inference time. Other metrics are unweighted category means; timings come from separate runners and exclude I/O and overlays.*

ResNet-18 recall varied sharply by product: 94.6% for metal nuts, 16.0% for screws and 10.5% for grids. Each product had its own fitted reference and threshold. A pilot therefore needs a product-specific acceptance decision.

[All 15 categories and real-image galleries](assets/mvtec_full/comparison.md) · [Per-category metrics](assets/mvtec_full/per_category.csv)

<!-- FULL_MVTEC_END -->

## Reproduce the case study

Extract the [MVTec AD metal nut category](https://www.mvtec.com/company/research/datasets/mvtec-ad) into `data/mvtec/metal_nut/`, preserving the train, test and ground_truth folders. Run from the repository root. The frozen weights download on first use.

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.benchmark_mvtec --root data/mvtec --category metal_nut --output runs/metal_nut
python -m scripts.review_report runs/metal_nut
```

The output includes dataset fingerprint, model configuration, versions, scores for every image and an attributed comparison figure. [Technical notes](docs/methodology.md) · [Reference run](assets/mvtec/metrics.json) · [Independent rerun](assets/metal_nut/metrics.json)

## Try the offline demo

The web demo uses synthetic circuit boards and a separate texture model. Generate example inputs and inspect them in the browser at http://127.0.0.1:8000.

```bash
python -m pip install -r requirements.txt
python -m inspectai.evaluate
python -m scripts.demo_samples
python -m uvicorn inspectai.api:app --host 127.0.0.1 --port 8000
```

[Demo preview](assets/preview.jpg) · [Synthetic metrics](assets/metrics.json)

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## References

MVTec Software GmbH, [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), Bergmann et al., CVPR 2019. The dataset and adapted gallery images use the original non-commercial licence. Retrieval is inspired by Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022.
