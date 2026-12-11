# Measured failure analysis

[Protocol](ablation.md) · [Results](../assets/ablation/README.md) · [Successful CI run](https://github.com/VictorMineto/InspectAI/actions/runs/48767143589)

All 42 candidate evaluations and unit tests succeeded. Dataset fingerprints match the original full benchmark, the split manifests are disjoint, and the per-image predictions match the holdout manifests.

## Decision

Keep the existing 192 px ResNet-18 detector and 95th-percentile calibration. All three development selections chose the 90th percentile, but the holdout scores are identical before and after selection: only the decision threshold changes.

| Product | Defects caught before / after | Normal parts flagged before / after | AUROC (both) | Pixel AP at 256 px (both) |
|---|---:|---:|---:|---:|
| Metal nut | 46/48 / 47/48 | 2/11 / 4/11 | 0.983 | 0.736 |
| Screw | 9/61 / 11/61 | 3/21 / 3/21 | 0.586 | 0.044 |
| Grid | 3/30 / 3/30 | 1/11 / 1/11 | 0.336 | 0.033 |

The development FPR constraint of 10% was exceeded on the holdout for nuts and screws. With only 10–21 normal images per development or holdout split, one false alert changes the observed FPR by roughly 5–10 percentage points. The constraint is not an industrial guarantee.

The lower threshold recovered scratch/020 on nuts but flagged good/009 and good/010. For screws it recovered scratch_head/007 and thread_top/019. It changed no grid decisions.

## Structural experiments

Development AUROC (not holdout estimates for unselected configurations):

| Candidate | Metal nut | Screw | Grid |
|---|---:|---:|---:|
| Baseline | 0.984 | 0.676 | 0.537 |
| 256 px | 0.978 | 0.587 | 0.559 |
| 384 px | 0.982 | 0.668 | 0.448 |
| Layers 1 + 2 + 3 | 0.982 | 0.646 | 0.552 |
| Layer 2 only | 0.972 | 0.653 | 0.670 |
| Bank 512 | 0.988 | 0.724 | 0.556 |
| Bank 2048 | 0.976 | 0.661 | 0.537 |
| Bank 4096 | 0.976 | 0.653 | 0.537 |
| Maximum patch distance | 0.982 | 0.686 | 0.604 |
| Top 5% mean | 0.972 | 0.698 | 0.504 |

Higher resolution alone does not reliably improve ranking. Screw recall at 256 px rose to 29.3% at 20% FPR; grid recall at 384 px rose to 29.6% at 30% FPR. For nuts, 384 px took 82.6 ms vs 28.2 ms at 192 px without improving development recall. The optional 512 px and 8192 bank variants were not run.

Layer 2 alone improved grid development AUROC to 0.670; the original texture baseline also ranked grids better than ResNet (full-test AUROC 0.784 vs 0.437). These observations motivate local, texture-sensitive representations but do not establish causal effects.

## Failure modes

Both configurations missed all 12 screw thread_side defects, detected only 1/12 manipulated_front and 3/13 scratch_neck defects. Both detected 3/6 grid thread defects and none of the 24 bent, broken, glue and metal_contamination defects.

Baseline detection counts grouped by original mask area (descriptive bins selected after viewing results):

| Defect area | Metal nut | Screw | Grid |
|---|---:|---:|---:|
| Below 0.1% | 0/0 | 0/1 | 0/0 |
| 0.1% to below 0.5% | 0/1 | 8/53 | 0/11 |
| 0.5% to below 1% | 2/2 | 1/7 | 0/11 |
| At least 1% | 44/45 | 0/0 | 3/8 |

All 61 screw defects cover less than 1% of their images; only nine were detected. None of the 22 grid defects below 1% was caught. Yet the screw median defect area is similar for detected (0.315%) and missed (0.287%) examples. Size alone does not explain the errors, and mask area is not defect width.

![Screw score versus defect area](../assets/ablation/screw/holdout_defect_area.png)

![Grid recall by defect type](../assets/ablation/grid/holdout_defects.png)

## Next experiment

Compare a faithful PatchCore reference (Wide ResNet-50-2 and published patch embedding and scoring) with the existing detector and a local texture reference. Investigate foreground alignment or local crops for screws and texture-sensitive features for grids. Compare localization and recall at low FPR, not only AUROC. The current retrospective holdout has now been examined; it cannot be a fresh blind test in subsequent work. An independent dataset or newly collected lot is needed for final claims.

No architecture or production decision threshold was changed in this analysis commit.

## Sources

[Metal nut development](../assets/ablation/metal_nut/development.csv) · [Screw development](../assets/ablation/screw/development.csv) · [Grid development](../assets/ablation/grid/development.csv). Per-image decisions and exact splits are in the corresponding result directories.
