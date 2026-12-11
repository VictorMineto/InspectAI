# Target-normal calibration and score fusion

Measured replay of the existing architecture predictions. Retrospective holdout, not independent validation.

- metal_nut: development choice **patchcore**, holdout 48/48 defects caught, 2/11 false alerts.
- screw: development choice **fusion_75_texture**, holdout 54/61 defects caught, 1/21 false alerts.
- grid: development choice **fusion_25_texture**, holdout 26/30 defects caught, 0/11 false alerts.

| Product | Candidate | Holdout AUROC | Defects caught | False alerts |
|---|---|---:|---:|---:|
| [metal_nut](metal_nut/README.md) | texture | 0.248 | 1/48 | 3/11 |
| [metal_nut](metal_nut/README.md) | patchcore | 0.998 | 48/48 | 2/11 |
| [metal_nut](metal_nut/README.md) | fusion_25_texture | 0.983 | 46/48 | 3/11 |
| [metal_nut](metal_nut/README.md) | fusion_50_texture | 0.744 | 35/48 | 3/11 |
| [metal_nut](metal_nut/README.md) | fusion_75_texture | 0.492 | 4/48 | 3/11 |
| [metal_nut](metal_nut/README.md) | fusion_max | 0.985 | 48/48 | 3/11 |
| [screw](screw/README.md) | texture | 0.980 | 53/61 | 1/21 |
| [screw](screw/README.md) | patchcore | 0.764 | 16/61 | 0/21 |
| [screw](screw/README.md) | fusion_25_texture | 0.846 | 24/61 | 0/21 |
| [screw](screw/README.md) | fusion_50_texture | 0.927 | 42/61 | 1/21 |
| [screw](screw/README.md) | fusion_75_texture | 0.976 | 54/61 | 1/21 |
| [screw](screw/README.md) | fusion_max | 0.766 | 16/61 | 0/21 |
| [grid](grid/README.md) | texture | 0.830 | 6/30 | 0/11 |
| [grid](grid/README.md) | patchcore | 0.955 | 24/30 | 0/11 |
| [grid](grid/README.md) | fusion_25_texture | 0.952 | 26/30 | 0/11 |
| [grid](grid/README.md) | fusion_50_texture | 0.948 | 26/30 | 0/11 |
| [grid](grid/README.md) | fusion_75_texture | 0.936 | 22/30 | 0/11 |
| [grid](grid/README.md) | fusion_max | 0.955 | 24/30 | 0/11 |

[Method and interpretation](../../docs/fusion.md).
