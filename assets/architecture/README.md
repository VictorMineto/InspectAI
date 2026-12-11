# Measured architecture comparison

Exploratory comparison; see [protocol](../../docs/architecture.md).

| Product | Method | AUROC | Recall | FPR | Pixel AP | Median CPU ms |
|---|---|---:|---:|---:|---:|---:|
| [metal_nut](metal_nut/README.md) | resnet18 | 0.982 | 94.6% | 9.1% | 0.746 | 21.8 |
| [metal_nut](metal_nut/README.md) | multiscale_texture | 0.282 | 2.2% | 9.1% | 0.265 | 28.9 |
| [metal_nut](metal_nut/README.md) | patchcore | 0.997 | 98.9% | 4.5% | 0.890 | 114.8 |
| [screw](screw/README.md) | resnet18 | 0.631 | 16.0% | 9.8% | 0.053 | 18.6 |
| [screw](screw/README.md) | multiscale_texture | 0.971 | 2.5% | 0.0% | 0.086 | 28.1 |
| [screw](screw/README.md) | patchcore | 0.723 | 40.3% | 9.8% | 0.284 | 120.5 |
| [grid](grid/README.md) | resnet18 | 0.437 | 10.5% | 4.8% | 0.023 | 18.7 |
| [grid](grid/README.md) | multiscale_texture | 0.844 | 1.8% | 0.0% | 0.055 | 27.3 |
| [grid](grid/README.md) | patchcore | 0.970 | 89.5% | 9.5% | 0.359 | 113.3 |
