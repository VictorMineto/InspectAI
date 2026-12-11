# Full measured industrial benchmark

All 15 categories; exploratory results, not independent validation.

| Method | Macro image AUROC | Macro recall | Macro FPR | Mean category median CPU ms |
|---|---:|---:|---:|---:|
| resnet18 | 0.864 | 69.8% | 10.7% | 27.3 |
| multiscale_texture | 0.776 | 42.1% | 11.2% | 35.6 |
| patchcore | 0.959 | 90.4% | 16.6% | 172.1 |
| patchcore_compact | 0.956 | 88.7% | 18.0% | 117.5 |
| patchcore_light | 0.917 | 77.4% | 16.3% | 55.2 |
| source_texture | 0.776 | 42.1% | 11.2% | 35.6 |
| source_patchcore | 0.959 | 90.4% | 16.6% | 172.1 |
| source_fusion_25_texture | 0.960 | 89.0% | 17.5% | 207.9 |
| source_fusion_50_texture | 0.940 | 73.2% | 16.2% | 207.9 |
| source_fusion_75_texture | 0.875 | 51.4% | 12.0% | 207.9 |
| source_fusion_max | 0.954 | 87.5% | 17.5% | 207.9 |

![Recall by category](recall.png)

![Accuracy/latency](latency.png)

![Stress comparison](robustness.png)

Fusion times are sums of branch timings; macro averages give each product equal weight.

| Product | Development-selected speed variant | Target-normal calibration |
|---|---|---|
| [bottle](bottle/README.md) | patchcore_compact | available |
| [cable](cable/README.md) | patchcore_compact | available |
| [capsule](capsule/README.md) | patchcore | available |
| [carpet](carpet/README.md) | patchcore | available |
| [grid](grid/README.md) | patchcore | available |
| [hazelnut](hazelnut/README.md) | patchcore_compact | available |
| [leather](leather/README.md) | patchcore_light | available |
| [metal_nut](metal_nut/README.md) | patchcore_light | available |
| [pill](pill/README.md) | patchcore | available |
| [screw](screw/README.md) | patchcore_compact | available |
| [tile](tile/README.md) | patchcore | available |
| [toothbrush](toothbrush/README.md) | patchcore_light | insufficient target normal images |
| [transistor](transistor/README.md) | patchcore_compact | available |
| [wood](wood/README.md) | patchcore_light | available |
| [zipper](zipper/README.md) | patchcore | available |

[All clean metrics](per_category.csv) · [Stress metrics](robustness.csv) · [Target-selected holdout](target_selected.csv) · [Protocol](../../docs/industrial.md)
