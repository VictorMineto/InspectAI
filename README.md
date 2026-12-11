# InspectAI

Detect defects on manufactured parts using photographs of normal products. InspectAI learns what a conforming part looks like, identifies unusual regions in a new image and tells an operator whether the part needs further inspection.

![A normal nut, a bent nut and a scratched nut from MVTec AD](assets/figures/metal-nut-examples.jpg)

Three real images from the metal nut test set. The orange region marks the annotated scratch, not a model prediction.

## 1. Problem and data

Industrial defects are often rare, and collecting labeled examples of every possible defect is expensive. Instead of training a classifier for each defect type, InspectAI learns from normal images only.

The [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) contains 15 product and texture categories, 3,629 normal training photographs and 1,725 test photographs. The test set includes normal and defective parts, with pixel-level defect masks. A separate detector is built for each category.

| Data split | Purpose |
|---|---|
| 80% of normal training images | Build the reference memory bank |
| Remaining normal training images | Estimate an anomaly threshold |
| Official test images and masks | Measure detection and localization |

The official test has been examined during development. Results are retrospective, not independent factory validation.

## 2. How the detector works

1. **Extract features.** Divide an image into local feature vectors using classical texture descriptors or intermediate layers of a frozen ImageNet CNN.
2. **Learn normal appearance.** Retain representative feature vectors from normal training images in a memory bank.
3. **Find unusual regions.** Compare each feature vector in a new image with its nearest normal reference using Euclidean distance. Large distances indicate unusual regions and form an anomaly map.
4. **Decide whether to flag the part.** Aggregate patch distances into one image score and compare it with a threshold fitted on separate normal calibration images.

The baseline uses the average of the highest 1% of patch distances. PatchCore uses the maximum distance with a local-density reweighting. Its Wide ResNet-50-2 features and projected greedy coreset follow the ideas in the [PatchCore paper](https://arxiv.org/abs/2106.08265), with a bounded CPU-oriented implementation rather than an exact reproduction.

![Anomaly maps for the metal nut category](assets/industrial/metal_nut/maps.jpg)

Left to right: original photograph, reference mask and anomaly overlays from the five models. Heatmaps show unusual regions, not predicted defect probabilities. [More examples and method details](assets/industrial/README.md).

## 3. Detection results

Recall is the proportion of defective parts flagged. The false-positive rate is the proportion of normal parts incorrectly flagged. AUROC measures how well the scores rank defective parts above normal parts across thresholds.

| Model | Image AUROC | Recall | False-positive rate | CPU latency |
|---|---:|---:|---:|---:|
| ResNet-18 | 86.4% | 69.8% | 10.7% | 27.3 ms |
| Multiscale texture | 77.6% | 42.1% | 11.2% | 35.6 ms |
| PatchCore | 95.9% | 90.4% | 16.6% | 172.1 ms |
| PatchCore Compact | 95.6% | 88.7% | 18.0% | 117.5 ms |
| PatchCore Light | 91.7% | 77.4% | 16.3% | 55.2 ms |

Equal-weight averages over the 15 categories. Thresholds are fitted at the 95th percentile of each model's normal calibration scores. CPU latency is the mean of category median prediction times, excluding image loading and HTTP overhead.

![Recall by product](assets/industrial/recall.png)

PatchCore improves defect recall by 20.6 percentage points over ResNet-18, at the cost of more false alerts and slower inference. The Compact variant reduces CPU latency by 31.7% with a 0.3-point AUROC loss.

**A closer look at three products**

| Product | Defects flagged, ResNet-18 | Defects flagged, PatchCore | Normal parts flagged, ResNet-18 / PatchCore |
|---|---:|---:|---:|
| Metal nut | 88/93 | 92/93 | 2/22 vs 1/22 |
| Screw | 19/119 | 48/119 | 4/41 vs 4/41 |
| Grid | 6/57 | 51/57 | 1/21 vs 2/21 |

The screw results illustrate why calibration matters: the multiscale texture score ranks defects well but the original threshold is too conservative. On a separate retrospective subset, recalibration with 20 additional normal screws raised detection from 1/61 to 53/61, with 1 false alert out of 21 normal screws. A hybrid recovered one more defect but requires both models. This is a different calibration protocol, not an improvement to the official-test table.

[Full results by category and anomaly maps](assets/industrial/README.md) · [Calibration and fusion](docs/fusion.md) · [Latency comparison](assets/industrial/latency.png)

## 4. Robustness

The detector was tested on real holdout photographs with simulated changes in illumination, noise, blur, rotation and resolution. The thresholds were kept fixed.

| Acquisition condition | PatchCore recall | False-positive rate |
|---|---:|---:|
| Clean | 90.3% | 14.9% |
| Brightness +30% | 99.6% | 37.8% |
| Rotation 5° | 98.3% | 77.2% |
| Rotation 15° | 100% | 100% |
| Gaussian blur (either tested level) | 100% | 100% |

These are category averages on the paired retrospective holdout, not the full-test averages above. A detector that flags every part is not useful, even if recall is 100%. Stable lighting, camera focus and part alignment are necessary before deployment.

[Robustness curves](assets/industrial/robustness.png) · [Experimental protocol](docs/industrial.md)

## 5. Local inspection station

The FastAPI application loads a versioned model for the selected product, displays the anomaly map, records inspections in SQLite and lets an operator confirm or correct a decision. An optional experimental quality gate can request a new photograph.

The Docker integration test successfully processed a normal nut and a bent nut, recorded an operator verdict and preserved the history after restart. A separate paced replay offered 30 real photographs at 5 requests/s: 28 completed, 2 were dropped and none returned an error. Observed throughput was 2.94 completed requests/s, including queue drain. This is local HTTP replay, not factory throughput.

[Static inspection screenshot](assets/demo/inspection.png) · [Measured replay and validation](assets/demo/README.md)

### Run locally

Download the original MVTec AD category into `data/mvtec/` and install Docker with Compose v2.

```bash
docker compose build
docker compose run --rm station python -m scripts.commission --root /data/mvtec --registry /state/registry.json --product metal_nut --method patchcore_light
docker compose up -d
```

Open [localhost:8000/station](http://127.0.0.1:8000/station). Models are fitted locally; the first run downloads pretrained weights.

[Installation and deployment](docs/deployment.md) · [Station API and data model](docs/station.md) · [Failure analysis](docs/ablation_analysis.md)

This is a research prototype. PASS means no anomaly flagged, not guaranteed conformity. The station is local-only without authentication; hybrid fusion and target-domain calibration are experimental and not deployed. Independent production data and validated acquisition limits are required before real use.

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
