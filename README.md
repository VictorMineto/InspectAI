# InspectAI

Which parts should an inspector check? InspectAI examines a photograph of a manufactured part and flags it when a region looks unusual. The practical question is whether it can catch defects without sending too many normal parts for review.

![A normal nut, a bent nut and a scratched nut from the test set. The last panel marks the scratch in orange.](assets/figures/metal-nut-examples.jpg)

The photos show three real metal nuts from MVTec AD. The detector flagged the bent nut and missed the scratch. The orange region in the last panel is the dataset annotation for the same scratch. Photos and masks by MVTec Software GmbH, adapted under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Method

1. **Learn what a normal part looks like.** For metal nuts, we start with 176 photos of conforming parts. We describe small regions of each photo and keep representative examples as a reference. We compare two ways to describe a region. The first measures colour, contrast and edges. The second uses a pretrained image model, ResNet-18, whose weights stay fixed.
2. **Set a review threshold.** For each new photo, we compare each region with its closest normal example. The average distance of the most unusual 1% of regions gives the photo a score. We score 44 other normal nuts and use the 95th percentile of their scores as the threshold. Each method gets its own threshold.
3. **Test both methods on the same unseen parts.** A score above the threshold sends the part for review. We compare these decisions with the known condition of 115 test nuts and count two things: defects caught and normal parts flagged by mistake.

## What happened on the metal nuts?

| On the same 115 photos | Defects caught out of 93 | False alarms out of 22 normal nuts |
|---|---:|---:|
| Colour and texture | 5 | 3 |
| ResNet-18 | 88 | 2 |

ResNet-18 caught 83 more defective nuts and produced one fewer false alarm on this test. Of the five defects it missed, three were scratches. Only 22 normal nuts were tested, so the false-alarm rate on a production line remains uncertain.

![Percentage of defective and normal nuts sent for review as the ResNet-18 threshold increases.](assets/figures/metal-nut-threshold.png)

Each curve shows what fraction of its group would be sent for review at a given score threshold. Read down the dashed line: the threshold chosen on the separate calibration set flagged 94.6% of defective nuts and 9.1% of normal nuts. Moving left catches more defects and also sends more normal parts to the inspector. [Scores for every nut](assets/metal_nut/predictions.csv)

## Does it work on other products?

We repeated the same procedure separately for all 15 MVTec AD categories, using a fresh normal reference for each product. The official test set contains 1,725 real photographs. Across categories, the average share of defects caught rose from 41.3% with texture features to 69.8% with ResNet-18.

![Detection rate for each product with texture features and ResNet-18](assets/figures/recall-by-product.png)

The metal nut result does not carry over to screws or grids. ResNet-18 caught 16.0% of defective screws and 10.5% of defective grids. A trial on a production line would need to establish which defects matter for that product and how many alerts the inspection team can handle.

## Why does the detector miss defects?

We tested 14 configurations on each of three products. The development split selected a lower threshold in all three cases. On the retrospective holdout, it caught only three more defects in total and flagged two more normal parts.

| Product | Defects caught before / after | Normal parts flagged before / after |
|---|---:|---:|
| Metal nut | 46/48 / 47/48 | 2/11 / 4/11 |
| Screw | 9/61 / 11/61 | 3/21 / 3/21 |
| Grid | 3/30 / 3/30 | 1/11 / 1/11 |

![Screw anomaly score against defect area](assets/ablation/screw/holdout_defect_area.png)

All 61 screw defects cover less than 1% of their images, but area alone does not explain the misses. The grid detector missed all 22 defects covering less than 1%. Higher resolution did not consistently improve development AUROC. We kept the original detector and threshold; more local features are a promising next experiment.

[Measured analysis and conclusions](docs/ablation_analysis.md) · [Protocol](docs/ablation.md) · [Complete results](assets/ablation/README.md). The holdout is a subset of the previously evaluated official test, not an independent production test.

## Comparing architectures

PatchCore (Wide ResNet-50-2) improves detection on the three difficult/representative categories. At thresholds fitted on the original normal calibration split, it catches 92/93 defective nuts, 48/119 defective screws and 51/57 defective grids, versus 88, 19 and 6 for ResNet-18. [Architecture comparison and anomaly maps](assets/architecture/README.md) · [Protocol](docs/architecture.md).

## Calibrating for a new product line

The multiscale texture score ranks screw defects well, but its original threshold is too conservative on the observed test distribution. Using 20 normal development screws as target-domain calibration, texture alone catches 53/61 defective screws on the separate retrospective holdout; a 75% texture / 25% PatchCore score catches 54/61. Both flag 1/21 normal screws. The hybrid's one-defect advantage is not enough to justify its extra cost.

| Screw holdout | Defects caught | False alerts |
|---|---:|---:|
| Original ResNet-18 | 9/61 | 3/21 |
| Original PatchCore | 24/61 | 1/21 |
| Recalibrated texture | 53/61 | 1/21 |
| Recalibrated hybrid | 54/61 | 1/21 |

[Calibration and fusion results](assets/fusion/README.md) · [Method and limitations](docs/fusion.md). These are retrospective results using extra target-normal calibration images, not a new official-test benchmark. The deployed detector is unchanged.

## Full benchmark and industrial stress tests

The extended experiment compares five standalone architectures and six source-calibrated score rules on all 15 MVTec AD categories. Two compact PatchCore variants target lower CPU latency. Each category is also tested on the same retrospective holdout under controlled illumination, blur, noise, rotation and resolution degradations with fixed clean thresholds.

[Full results and run status](assets/industrial/README.md) · [Experimental protocol and limitations](docs/industrial.md). No new performance values are claimed until the workflow completes.

## Inspection station

A local multi-product station now supports versioned model artifacts, optional acquisition quality checks, anomaly maps, human review and a persistent SQLite inspection history. A paced replay script submits real MVTec photographs through the API and records queue delay, throughput and dropped arrivals. Commission product models before using the station.

[Setup, replay and limitations](docs/station.md). This is a local research prototype, not an approved production control system.

## Reproduce the metal nut experiment

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract the metal nut category into `data/mvtec/metal_nut/`, preserving the original folder structure. Run the following commands from the repository root. The pretrained weights download on first use.

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.benchmark_mvtec --root data/mvtec --category metal_nut --output runs/metal_nut
python -m scripts.review_report runs/metal_nut
```

- [Technical method](docs/methodology.md)
- [Metal nut error analysis](assets/metal_nut/review.md)
- [Full results and photos for all 15 categories](assets/mvtec_full/comparison.md)

<details>
<summary>Reference measurements</summary>

<!-- REAL_BENCHMARK_START -->

[Metal nut benchmark](assets/mvtec/metrics.json)

<!-- REAL_BENCHMARK_END -->

<!-- FULL_MVTEC_START -->

[Measurements by product](assets/mvtec_full/per_category.csv)

<!-- FULL_MVTEC_END -->

</details>
