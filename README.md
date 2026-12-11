# InspectAI

**Which parts should a quality inspector take a closer look at?** InspectAI learns what a conforming product looks like from photographs. Given a new photo, it flags unusual parts for review and highlights the regions that contributed to the alert.

![Three real metal nuts and the annotation for a missed scratch](assets/figures/metal-nut-examples.jpg)

The same detector correctly passed the normal nut and flagged the bent nut, but missed the scratch. The last panel shows the dataset annotation for that scratch. These are official MVTec AD test images (`good/000`, `bent/000`, `scratch/000`). Photos and masks by MVTec Software GmbH, resized and annotated under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Data and evaluation design

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) contains real photographs of 15 product and material categories, including metal nuts, bottles, wood and leather. Each category gets its own detector. The experiment keeps the official test set intact.

| Images across 15 categories | Count | What they are used for |
|---|---:|---|
| Normal reference images | 2,908 | Learn the range of normal appearances for each product. |
| Separate normal calibration images | 721 | Set an alert threshold independently for each product and model. |
| Official test images | 1,725 | Count false alarms on 467 normal images and missed defects on 1,258 defective images. The expert masks show where defects are located. |

The browser demo uses **synthetic circuit boards** generated locally. All results and photographs in this case study come from MVTec AD.

## How a photograph becomes an alert

Both models divide an image into small regions called *patches*. They differ in what they record about each patch.

| Feature extractor | What describes a patch? | Why compare it? |
|---|---|---|
| **Texture baseline** | Six measurements covering colour, intensity variation and horizontal and vertical gradients. | A fast CPU baseline tests how far simple local measurements can go. |
| **Frozen ResNet-18** | A 384-value description from two intermediate layers of a network pretrained on ImageNet. Its weights stay fixed. | Learned features can capture patterns the six texture measurements miss. |

```mermaid
flowchart TD
    A["Normal reference photos"] --> B["Store representative patch descriptions"]
    B --> C["Compare patches with their nearest normal reference"]
    D["New photo"] --> C
    C --> E["Heatmap of unusual regions"]
    C --> F["Average the most unusual 1% of patches"]
    G["Alert threshold from separate normal photos"] --> H{"Score above threshold?"}
    F --> H
    H -->|Yes| I["Send for review"]
    H -->|No| J["Pass"]
```

For a fair comparison, both methods use the same split, 192 × 192 inputs and a budget of 1,024 normal patch descriptions. Each threshold is the 95th percentile of its model’s normal calibration scores. The measured false-alarm rate can differ on new images. [Implementation and scoring details](docs/methodology.md)

## Results across products

**How many defective parts does each model actually flag?** At the calibrated thresholds, the texture model catches 41.3% on average across categories and ResNet-18 catches 69.8%. Each category has equal weight.

![Recall for both extractors on each of the 15 product categories](assets/figures/recall-by-product.png)

The choice of extractor matters most for metal nuts, where recall rises from 5.4% to 94.6%. Both methods catch only 10.5% of defective grids. A quality team evaluating grids would have little reason to advance this configuration at its current threshold. [Counts and metrics by category](assets/mvtec_full/per_category.csv) · [Real-image galleries for all 15 categories](assets/mvtec_full/comparison.md)

<details>
<summary>Benchmark metrics and CPU timings</summary>

**Image AUROC** measures how well the scores rank defective images above normal ones across thresholds. **Pixel average precision (AP)** measures how well the heatmap ranks annotated defect pixels. **Recall** counts the share of defective images flagged at the chosen threshold. **Precision** counts the share of flags that correspond to defects.

<!-- FULL_MVTEC_START -->

**1,725 official test images across all 15 categories.** 2,908 normal fitting images and 721 independent normal calibration images.

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU latency* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 73.07% | 86.69% | 30.39% | 88.00% | 41.30% | 50.54% | 10.38 ms |
| Frozen ResNet-18 | 86.44% | 94.45% | 39.62% | 92.98% | 69.80% | 76.33% | 26.10 ms |

ResNet-18 vs texture: **+13.37 pp** image AUROC and **+9.23 pp** pixel AP.

*Unweighted mean across categories of each category's median CPU inference time. Other metrics are unweighted category means; timings come from separate runners and exclude I/O and overlays.*

<!-- FULL_MVTEC_END -->

</details>

## A closer look at the metal nuts

![Input, reference defect mask, texture overlay and ResNet overlay for the same bent nut](assets/metal_nut/comparison.jpg)

Read the panels from left to right. The white mask marks the labelled defect. The two overlays show where each model found unusual patches. On this bent nut, only ResNet raised an alert. Heat intensity is scaled separately using each model’s normal calibration images.

| Decision on 115 test photos | Texture | ResNet-18 |
|---|---:|---:|
| Defective nuts flagged for review | 5 of 93 | **88 of 93** |
| Defective nuts passed | 88 of 93 | **5 of 93** |
| Normal nuts sent for review | 3 of 22 | **2 of 22** |

**What would justify a pilot?** Three of the five missed defects were scratches. A quality engineer would first need to judge their severity. The next step would be to run alongside existing inspection on consecutive production lots and count both missed defects and alerts per shift. With just 22 normal test nuts, the observed false-alarm rate of 9.1% has a wide 95% Wilson interval (2.5% to 27.8%).

[Error breakdown and uncertainty](assets/metal_nut/review.md) · [Decision and score for every test image](assets/metal_nut/predictions.csv)

<details>
<summary>Metal nut reference measurements</summary>

<!-- REAL_BENCHMARK_START -->

| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical texture | 0.3089 | 0.8764 | 0.3723 | 0.6250 | 0.0538 | 0.0990 | 7.79 |
| Frozen ResNet-18 | 0.9819 | 0.9736 | 0.7460 | 0.9778 | 0.9462 | 0.9617 | 26.10 |

ResNet-18 minus texture: **+67.30 pp** image AUROC; **+37.37 pp** pixel AP. CPU latency ratio: **3.35x**.

Both models: 176 normal fitting images, 44 separate normal calibration images, 115 official test images (22 normal / 93 defective). Identical 192×192 inputs, patch budget 1024, seed 42, normal-only 95th-percentile calibration; timings exclude I/O and overlay rendering.

Dataset: MVTec AD, metal_nut (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0). Research benchmark only. [Full metrics and provenance](assets/mvtec/metrics.json).

<!-- REAL_BENCHMARK_END -->

</details>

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
