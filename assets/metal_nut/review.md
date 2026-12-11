# Inspection review for metal_nut

Every row uses the official test split and the threshold fixed on normal calibration images.

| Extractor | Defects flagged (95% interval) | Normal parts flagged (95% interval) | Reviews |
|---|---:|---:|---:|
| texture | 5/93 · 5.4% (2.3–12.0%) | 3/22 · 13.6% (4.7–33.3%) | 8/115 |
| resnet18 | 88/93 · 94.6% (88.0–97.7%) | 2/22 · 9.1% (2.5–27.8%) | 90/115 |

Wilson intervals describe sampling uncertainty within this benchmark. Production lots may have different defect types and imaging conditions.

## Errors by defect type

| Extractor | Test group | Images | Sent for review | Passed |
|---|---|---:|---:|---:|
| resnet18 | bent | 25 | 24 | 1 |
| resnet18 | color | 22 | 21 | 1 |
| resnet18 | flip | 23 | 23 | 0 |
| resnet18 | good | 22 | 2 | 20 |
| resnet18 | scratch | 23 | 20 | 3 |
| texture | bent | 25 | 1 | 24 |
| texture | color | 22 | 2 | 20 |
| texture | flip | 23 | 1 | 22 |
| texture | good | 22 | 3 | 19 |
| texture | scratch | 23 | 1 | 22 |

## Missed defects with ResNet-18

`bent/007`, `color/004`, `scratch/000`, `scratch/020`, `scratch/022`

## What would the review queue look like?

Illustrative workload for 1,000 parts with a hypothetical 1% defect prevalence. This calculation holds the observed detection and false-alarm rates fixed. Actual workload requires consecutive production samples.

| Extractor | Expected true alerts | Expected false alerts | Expected missed defects |
|---|---:|---:|---:|
| texture | 0.5 | 135.0 | 9.5 |
| resnet18 | 9.5 | 90.0 | 0.5 |

[Image decisions and scores](predictions.csv) · [Benchmark configuration and metrics](metrics.json)
