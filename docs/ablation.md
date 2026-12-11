# Why does the detector miss defects?

## Existing measurements

These are measured results from the original full MVTec AD benchmark, not results from the new ablation.

| Product | Extractor | Image AUROC | Pixel AUROC | Pixel AP | Detected / defective | False alerts / normal |
|---|---|---:|---:|---:|---:|---:|
| Metal nut | Texture | 0.309 | 0.876 | 0.372 | 5/93 | 3/22 |
| Metal nut | ResNet-18 | 0.982 | 0.974 | 0.746 | 88/93 | 2/22 |
| Screw | Texture | 0.787 | 0.948 | 0.037 | 3/119 | 0/41 |
| Screw | ResNet-18 | 0.631 | 0.958 | 0.053 | 19/119 | 4/41 |
| Grid | Texture | 0.784 | 0.700 | 0.082 | 6/57 | 0/21 |
| Grid | ResNet-18 | 0.437 | 0.752 | 0.023 | 6/57 | 1/21 |

[Original measurements](../assets/mvtec_full/metrics.json).

On screws, high pixel AUROC but low pixel AP is consistent with severe pixel imbalance and poor precision of localization. It does not prove that the image-score aggregation is the cause. On grids the ResNet image AUROC is below 0.5, while texture features rank images better; lowering the threshold alone cannot repair the ranking. The metal nut is a positive control; three of its five missed defects are scratches.

## Experimental questions

| Factor | Reference | Alternatives |
|---|---|---|
| Input resolution | 192 px | 256, 384 (512 with extended run) |
| Frozen ResNet-18 layers | 2 + 3 | 1 + 2 + 3; 2 |
| Memory bank | 1,024 vectors | 512, 2,048, 4,096 (8,192 extended) |
| Image aggregation | Mean of top 1% | Max, top 0.1%, top 5% |
| Normal calibration quantile | 0.95 | 0.90, 0.975, 0.99 |

Each candidate changes exactly one factor relative to the reference. The default experiment uses 14 configurations; the extended experiment adds two more. Backbone comparisons belong to the subsequent architecture study. The patch extractor uses frozen weights, the fit is normal-only, and the memory bank uses uniform candidate sampling and greedy k-center. The ablation uses streaming full-patch moments to keep memory bounded; the float64 moment calculation may differ slightly from the original in-memory float32 reference. The baseline is rerun within the same protocol.

## Separation of data

The original normal train split is reused: 80% fitting and 20% threshold calibration (integer rounding). The official test images are partitioned by defect type into development and retrospective holdout subsets using a separate fixed seed. Development labels select the model, not its threshold; every threshold is calculated on normal calibration data only. Selection prioritizes development false-positive rate at most 10%, then recall, AUROC, lower FPR and latency. If none meets the constraint, choose the lowest FPR first.

The official test has already been used for the earlier benchmark, so this is not a pristine blind evaluation. It is an exploratory comparison with a locked retrospective holdout, not independent evidence of generalization. A fresh dataset or production lot is required before claiming that the chosen configuration generalizes. No tuning on holdout results.

## Reproduce

From the repository root, extract the three complete MVTec AD categories into data/mvtec. Use the original dataset under its research-only license (CC BY-NC-SA 4.0).

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.ablation --root data/mvtec --category metal_nut --output runs/ablation/metal_nut
python -m scripts.ablation --root data/mvtec --category screw --output runs/ablation/screw
python -m scripts.ablation --root data/mvtec --category grid --output runs/ablation/grid
```

Add `--extended` for the two more expensive variants. The GitHub Actions workflow runs the three default studies separately using the same pinned MVTec AD mirror as the original benchmark.

Each run exports the exact split manifest, dataset fingerprint, model configuration, all development scores and timings, final baseline/selected metrics, per-image decisions, recall by defect, and four figures: development accuracy/latency, holdout ROC, defect-type recall and score versus defect area. Pixel AP uses a common 256-pixel evaluation grid on the holdout; it is not directly comparable to the old 192-pixel AP. Timings measure patch extraction, search and aggregation, excluding image I/O and overlay rendering. The development latency includes evaluating all aggregation variants for the baseline, so small timing differences should not be overinterpreted.

The 10% FPR constraint is illustrative, not an industrial acceptance specification. Small normal sample sizes make FPR estimates noisy. Results cannot establish a production review budget or the ability to detect defects below the camera resolution.

## New measured results

All three default studies completed successfully. See the [measured analysis](ablation_analysis.md) and [per-category reports](../assets/ablation/README.md). The historical benchmark remains unchanged; optional extended variants were not run.
