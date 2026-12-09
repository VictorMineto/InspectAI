| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 0.3089 | 0.8764 | 0.3723 | 0.6250 | 0.0538 | 0.0990 | 7.79 |
| Frozen ResNet-18 | 0.9819 | 0.9736 | 0.7460 | 0.9778 | 0.9462 | 0.9617 | 26.10 |

ResNet-18 minus texture: **+67.30 pp** image AUROC; **+37.37 pp** pixel AP. CPU latency ratio: **3.35x**.

Both models: 176 normal fitting images, 44 separate normal calibration images, 115 official test images (22 normal / 93 defective). Identical 192×192 inputs, patch budget 1024, seed 42, normal-only 95th-percentile calibration; timings exclude I/O and overlay rendering.

Dataset: MVTec AD, metal_nut (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0). Research benchmark only. [Full metrics and provenance](assets/mvtec/metrics.json).
