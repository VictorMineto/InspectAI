# Methodology

The normal-only fitting step standardizes patch descriptors using the training mean and standard deviation. An approximate greedy k-center algorithm selects a representative subset from a seeded candidate pool. At inference each standardized patch is assigned the Euclidean distance to its nearest bank element. The image score is the mean of the largest 1% of patch distances, before smoothing. The pixel map is Gaussian-smoothed and bilinearly resized to image coordinates.

The default texture backend uses local RGB means, intensity standard deviation and horizontal and vertical absolute gradients. The optional frozen ResNet-18 uses ImageNet normalization, layer2 and layer3 features, local average pooling and interpolation to a shared spatial grid. Unlike the original PatchCore formulation, this implementation standardizes features, uses a bounded random candidate pool and does not implement the original image-score reweighting.

## Evaluation

Synthetic test seeds are disjoint from fitting and calibration seeds. Synthetic boards share an aligned template; only illumination, noise and defect parameters vary. The benchmark is a controlled sanity check, not an estimate of field performance. The normal calibration threshold is independent of test labels. AUROC and average precision are computed on image scores and on flattened pixel scores after resizing each image and reference mask to the common model resolution. Pixel AP is reported because defects occupy relatively few pixels. Precision, recall and F1 use the fixed threshold. Latency uses the median of prediction wall time, excluding I/O and overlay generation.

For MVTec AD, use a separate memory bank for each category. Preserve the official test split. Reserve normal training images for calibration. Report performance per category rather than extrapolating from synthetic data.

## Controlled failure analysis

See [the ablation protocol](ablation.md) for the controlled investigation of the metal nut, screw and grid categories. It uses a separate retrospective development and holdout subset of the previously evaluated official test; neither is an independent production dataset.

## Next experiments

Vary memory-bank size, evaluate threshold stability across larger normal calibration sets and assess lighting, pose changes and spatially inconsistent defects. Check false negatives with a human reviewer before any deployment.

## From a score to a quality decision

Keep the threshold fixed while auditing the test set. Join the per-image decisions by image identifier to see where the models disagree. Compare recall separately for each defect type. A rare but critical failure can be hidden by high overall recall. A normal part sent for review consumes inspection capacity. A defective part that passes creates a different risk whose cost depends on severity.

Estimate review workload using the line's observed defect prevalence. For N parts, prevalence p, recall r and false-positive rate f, the expected review count is N × [p × r + (1 − p) × f]. The case study uses 1% solely to illustrate sensitivity to prevalence. The MVTec test split deliberately contains many defects, so its alert precision cannot establish a production review budget.

For a shadow trial, keep the current quality process in place and log both decisions for consecutive lots. Agree acceptable misses by severity, reviewer capacity and end-to-end cycle time with the quality owner before trialling. Record product variant, shift and lighting so that discrepancies can be traced. Inspect accepted as well as flagged parts to avoid verification bias.
