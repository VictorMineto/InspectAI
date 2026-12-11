# Calibration transfer and late score fusion

The architecture benchmark exposed a mismatch for screws: the multiscale texture score ranks anomalous images well (AUROC 0.971), yet the original normal-only 95th-percentile threshold detects only 3 of 119 defects. This suggests threshold transfer is a major practical issue, although the cause of the score distribution shift is not established.

## Method

Reuse the exact paired per-image scores from stage 2, identified by image path and existing development/holdout split. The models are not retrained. Normalize each score by its positive original calibration threshold, producing dimensionless scores T (texture) and P (PatchCore). Test T, P, 0.25T+0.75P, 0.5T+0.5P, 0.75T+0.25P and max(T,P). For each candidate, estimate a new threshold from normal development images only, with the upper order statistic k = ceil((n+1)*0.9), and send images with scores strictly above it for review. The requested marginal false-alarm level is 10%; a fixed score and exchangeable independent calibration/test normals are required for its split-conformal interpretation. These assumptions are not verified here; after candidate selection there is no general conformal guarantee.

Select by recall on labeled development defects, then development AUROC, preferring single methods on ties. The development normal set is also used for threshold fitting, so development FPR is not an independent estimate. Holdout labels do not determine the threshold or selection rule. All data have previously been examined; these are exploratory results, not a new independent test. Target-domain normal images come from the original official test's development portion, rather than the original normal training split. This is a different calibration protocol and cannot be advertised as a comparable official MVTec benchmark. Report all candidates and the fixed development choice, including the small sample counts.

## Measured conclusions

On the screw holdout, texture alone improves from 1/61 defects caught (0/21 false alerts) to 53/61 (1/21) after target-normal calibration. The development-selected 75% texture / 25% PatchCore mixture catches 54/61 with 1/21 false alerts, AUROC 0.976 versus 0.980 for texture alone. The extra detected defect does not establish a meaningful hybrid advantage. The texture-only median CPU latency was 28.1 ms in the prior experiment, vs 120.5 ms for PatchCore; the two-branch hybrid is not directly timed and requires both evaluations. Prefer texture as a candidate for screw screening if independently confirmed. PatchCore remains the stronger candidate for metal nuts and grids, and localizes screw defects better than texture in the earlier pixel benchmark.

The new thresholds use 20 target normals for screws, 11 for nuts and 10 for grids. The original source threshold corresponds to normalized score 1. Screw texture's new threshold is about 0.784: a large change, but this alone does not establish why the distributions differ. Target-normal calibration can be realistic when commissioning a new product line, provided the reference parts are verified conforming and collected independently of the final production trial.

No pixel-map fusion is claimed: these experiments combine image scores only. Pixel localization, actual end-to-end hybrid latency, sensitivity to calibration sample selection, and independent production-like validation remain to be tested before changing the deployed API.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m scripts.fusion --input assets/architecture --output runs/fusion
```

This replays real, previously measured scores without image downloads or GPU. The script exports metrics, paired predictions, ROC curves and score-distribution plots. The committed numerical reports were computed directly from the existing CSV scores; source Git blob hashes identify those exact inputs. The Python script recomputes equivalent metrics and records a SHA-256 of the CSV bytes. Unit tests cover normalization and calibration order statistics.

[Full results](../assets/fusion/README.md).
