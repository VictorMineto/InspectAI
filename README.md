# InspectAI

Machine learning for visual quality control. Given photographs of conforming manufactured parts, InspectAI learns their normal appearance and detects unusual regions in new images.

![Normal, bent and scratched metal nuts from MVTec AD](assets/figures/metal-nut-examples.jpg)

Real test photographs. The orange region marks the annotated scratch, not a model prediction.

## Problem and data

Industrial defects are rare and difficult to label exhaustively. Rather than training a classifier for every defect type, the detector learns from normal photographs only.

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) provides 15 product and texture categories, 3,629 normal training photographs and 1,725 test photographs. Each category has its own detector. About 80% of the normal training images build the reference bank; the remaining normal images calibrate the decision threshold. Test images and pixel-level defect masks measure detection and localization.

## Method: PatchCore

[PatchCore](https://arxiv.org/abs/2106.08265) (CVPR 2022) combines deep feature extraction with nearest-neighbor anomaly detection.

**Learning normal appearance.** A frozen Wide ResNet-50-2 pretrained on ImageNet extracts local features from its intermediate layers. Nearby features are pooled into patch embeddings. A greedy k-center algorithm selects 2,048 representative vectors for the memory bank, using a random projection to reduce the cost of selection. The CNN weights are not fine-tuned.

**Detecting defects.** For a new image, each patch embedding is compared with its closest normal reference using Euclidean distance. Large distances indicate unusual regions. Interpolating and smoothing these distances produces an anomaly map; the largest distance, reweighted by its local neighborhood, gives an image-level score. A threshold estimated from normal calibration images determines whether the part is flagged for review.

![Real metal nut anomaly maps](assets/architecture/metal_nut/maps.jpg)

For each defect type: original image, reference mask, ResNet-18 overlay, multiscale texture overlay and PatchCore overlay. The heatmaps represent anomaly scores, not defect probabilities.

The implementation is a CPU-oriented adaptation of the paper, not an exact reproduction of its published configuration. Two simpler baselines use multiscale image texture statistics or frozen ResNet-18 features, with the mean of the largest 1% of patch distances as the image score.

### Machine learning and mathematical tools

| Area | Application |
|---|---|
| Deep learning | CNN feature extraction and transfer learning |
| Nonparametric learning | Normal reference bank and nearest-neighbor detection |
| Image processing | Gaussian filtering, gradients, multiscale texture features and anomaly maps |
| Linear algebra and optimization | Euclidean distances, random projections and greedy k-center selection |
| Statistics | Quantile-based threshold calibration, ROC curves and error analysis |

## Results

| Method | Image AUROC | Recall | False-positive rate | CPU latency |
|---|---:|---:|---:|---:|
| Multiscale texture | 77.6% | 42.1% | 11.2% | 35.6 ms |
| ResNet-18 | 86.4% | 69.8% | 10.7% | 27.3 ms |
| PatchCore | 95.9% | 90.4% | 16.6% | 172.1 ms |

Equal-weight averages across 15 categories. Recall is the share of defective parts flagged; false-positive rate is the share of normal parts incorrectly flagged. AUROC measures ranking quality across thresholds. Each threshold is the 95th percentile of normal calibration scores. CPU latency is the mean of category median prediction times, excluding image loading and HTTP overhead.

| Product | Defects flagged, ResNet-18 | Defects flagged, PatchCore |
|---|---:|---:|
| Metal nut | 88/93 | 92/93 |
| Screw | 19/119 | 48/119 |
| Grid | 6/57 | 51/57 |

PatchCore improves average recall by 20.6 percentage points over ResNet-18, but increases false alerts and latency. Screws remain difficult. A separate [calibration study](docs/fusion.md) shows that the texture score can rank screw defects well even when its original threshold is poorly adapted to the target images.

[Full results by category and anomaly maps](assets/industrial/README.md) (includes archived architecture experiments).

## Robustness

With thresholds fixed on clean normal images, simulated acquisition changes on the retrospective holdout expose substantial false alarms:

| Condition | PatchCore recall | False-positive rate |
|---|---:|---:|
| Clean | 90.3% | 14.9% |
| Brightness +30% | 99.6% | 37.8% |
| Rotation 5° | 98.3% | 77.2% |
| Rotation 15° | 100% | 100% |
| Gaussian blur (either tested level) | 100% | 100% |

High recall is meaningless if every part is flagged. Stable lighting, focus and alignment are critical. [Experimental protocol](docs/industrial.md).

## Local inspection station

A FastAPI application loads a detector for the selected product, displays the anomaly map, stores decisions in SQLite and allows human review. Docker provides a reproducible CPU environment. The main deployment uses PatchCore; the two baselines remain available for comparison.

Download the original MVTec AD category into `data/mvtec/`, then run:

```bash
docker compose build
docker compose run --rm station python -m scripts.commission --root /data/mvtec --registry /state/registry.json --product metal_nut --method patchcore
docker compose up -d
```

Open [localhost:8000/station](http://127.0.0.1:8000/station). Models are fitted locally; pretrained weights download on first use.

[Deployment guide](docs/deployment.md) · [Station API](docs/station.md) · [Recorded validation](assets/demo/README.md)

The benchmark is retrospective, not independent factory validation. The station is a local research prototype without authentication. PASS means no anomaly flagged, not guaranteed conformity. The optional acquisition gate and target-domain calibration require further validation; fusion remains experimental.

Photos and masks: MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

<details>
<summary>Historical benchmark references</summary>

<!-- REAL_BENCHMARK_START -->

[Metal nut benchmark](assets/mvtec/metrics.json)

<!-- REAL_BENCHMARK_END -->

<!-- FULL_MVTEC_START -->

[Measurements by product](assets/mvtec_full/per_category.csv)

<!-- FULL_MVTEC_END -->

</details>
