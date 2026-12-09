# Methodology

The normal-only fitting step standardizes patch descriptors using the training mean and standard deviation. An approximate greedy k-center algorithm selects a representative subset from a seeded candidate pool. At inference each standardized patch is assigned the Euclidean distance to its nearest bank element. The image score is the mean of the largest 1% of patch distances, before smoothing. The pixel map is Gaussian-smoothed and bilinearly resized to image coordinates.

The default texture backend uses local RGB means, intensity standard deviation and horizontal and vertical absolute gradients. The optional frozen ResNet-18 uses ImageNet normalization, layer2 and layer3 features, local average pooling and interpolation to a shared spatial grid. Unlike the original PatchCore formulation, this implementation standardizes features, uses a bounded random candidate pool and does not implement the original image-score reweighting.

## Evaluation

Synthetic test seeds are disjoint from fitting and calibration seeds. Synthetic boards share an aligned template; only illumination, noise and defect parameters vary. The benchmark is a controlled sanity check, not an estimate of field performance. The normal calibration threshold is independent of test labels. AUROC and average precision are computed on image scores and on flattened pixel scores after resizing each image and reference mask to the common model resolution. Pixel AP is reported because defects occupy relatively few pixels. Precision, recall and F1 use the fixed threshold. Latency uses the median of prediction wall time, excluding I/O and overlay generation.

For MVTec AD, use a separate memory bank for each category. Preserve the official test split. Reserve normal training images for calibration. Report performance per category rather than extrapolating from synthetic data.

## Next experiments

Compare texture and ResNet18 backends on the same MVTec categories, vary memory-bank size, evaluate threshold stability across larger normal calibration sets and assess lighting, pose changes and spatially inconsistent defects. Check false negatives with a human reviewer before any deployment.
