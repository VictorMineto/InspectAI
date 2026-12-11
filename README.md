# InspectAI

Visual inspection of manufactured parts from a small reference collection of normal images. The system assigns an anomaly score, highlights suspicious regions and routes uncertain parts to a human inspector.

![Real industrial parts and a scratch annotation](assets/figures/metal-nut-examples.jpg)

## Inspection station

Select a product, upload one or more photographs and inspect the resulting anomaly maps. Decisions, model versions and operator reviews are stored in SQLite. An optional experimental acquisition gate can request a new photograph instead of classifying a poor-quality image.

<!-- DEMO_START -->

![Actual station demonstration](assets/demo/station.gif)

[Captured inspection decisions and replay measurements](assets/demo/README.md).

<!-- DEMO_END -->

Run locally with Docker (download MVTec AD and extract the chosen category into `data/mvtec/` first):

```bash
docker compose build
docker compose run --rm station python -m scripts.commission --root /data/mvtec --registry /state/registry.json --product metal_nut --method patchcore_light
docker compose up -d
```

Open [localhost:8000/station](http://127.0.0.1:8000/station). [Full setup, replay and limitations](docs/deployment.md).

## Method

The detector extracts local features from normal training photographs and retains representative patches in a memory bank. Each patch in a new photograph is compared with its nearest normal reference. A threshold fitted on separate normal calibration images determines whether the part is sent for review.

The project compares classical texture descriptors, frozen ResNet-18 and a CPU-oriented PatchCore implementation. Two compact PatchCore variants reduce the reference bank and embedding dimension; the light variant also replaces Wide ResNet-50-2 with ResNet-18. The methods do not require labeled defects for fitting the memory bank.

## Results on MVTec AD

15 categories, 3,629 normal training photographs, 1,725 official test photographs. Values below are equal-weight category averages; CPU times are means of category medians from the same benchmark.

| Method | Image AUROC | Recall | False-positive rate | CPU ms |
|---|---:|---:|---:|---:|
| ResNet-18 | 0.864 | 69.8% | 10.7% | 27.3 |
| Multiscale texture | 0.776 | 42.1% | 11.2% | 35.6 |
| PatchCore | 0.959 | 90.4% | 16.6% | 172.1 |
| PatchCore Compact | 0.956 | 88.7% | 18.0% | 117.5 |
| PatchCore Light | 0.917 | 77.4% | 16.3% | 55.2 |

![Detection recall by product](assets/industrial/recall.png)

PatchCore Compact cuts mean category median latency by 31.7% relative to PatchCore, with a 0.003 AUROC reduction. False alerts remain substantial. A screw-specific texture calibration experiment recovered 53 of 61 defective screws with 1 false alert out of 21 normal screws; score fusion recovered one additional defect. That retrospective experiment used extra target-normal calibration images and is not directly comparable with the official-test table.

![Accuracy versus CPU latency](assets/industrial/latency.png)

## Robustness and limitations

![Acquisition stress results](assets/industrial/robustness.png)

On the paired retrospective holdout, PatchCore flags all normal images under both simulated blur levels and 15-degree rotation. A high recall under corruption is not evidence of good detection when the false-positive rate is 100%. Orientation, lighting and camera sharpness require controlled acquisition, a validated quality gate and new representative normal reference parts.

The benchmark is exploratory: official test images have been examined during earlier development. MVTec AD is licensed CC BY-NC-SA 4.0; this is a research prototype, not a validated production system. PASS means no anomaly flagged, not certified conforming. The local station supports standalone model configurations; target-normal calibration and score fusion remain experimental, not deployed.

## Reproducibility

- [Full benchmark, per-category results and anomaly maps](assets/industrial/README.md)
- [Experimental protocol and latency / robustness methodology](docs/industrial.md)
- [Architecture comparison](assets/architecture/README.md) and [calibration / fusion](docs/fusion.md)
- [Failure analysis and ablations](docs/ablation_analysis.md)
- [Deployment and local inspection station](docs/deployment.md)

Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0.

<details>
<summary>Historical benchmark references</summary>

<!-- REAL_BENCHMARK_START -->

[Metal nut benchmark](assets/mvtec/metrics.json)

<!-- REAL_BENCHMARK_END -->

<!-- FULL_MVTEC_START -->

[Measurements by product](assets/mvtec_full/per_category.csv)

<!-- FULL_MVTEC_END -->

</details>
