# Local inspection station

InspectAI now exposes a multi-product station at /station alongside the legacy single-model endpoint. It is an engineering prototype, not a certified quality-control system.

## Commission a product

Use the original MVTec AD data layout and install deep dependencies.

```bash
python -m pip install -r requirements-deep.txt
python -m scripts.commission --root data/mvtec --product metal_nut --method patchcore
python -m scripts.commission --root data/mvtec --product screw --method multiscale_texture
python -m scripts.commission --root data/mvtec --product grid --method patchcore
uvicorn inspectai.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/station. Each command fits a versioned NPZ artifact using normal training images, calibrates the image threshold on separate normal training images, and records the artifact checksum, dataset fingerprint and model configuration. Models are not shipped in the repository; they must be commissioned locally. The method is explicitly chosen by the operator/engineer, not automatically selected using the exploratory benchmark alone. The example methods are research candidates, not an approved configuration; source Q95 is deliberately used, so screw texture does not reproduce the target-normal recalibration results. Target-domain commissioning and score fusion are not yet deployed. The registry can hold all 15 categories. Restart the server after commissioning to reload it. Frozen network weights are reconstructed from torchvision; download on first use. Artifacts are trusted local files and do not use pickle.

Optional --quality-gate enables exploratory brightness, clipping, sharpness and minimum-resolution limits from clean calibration normals. Disabled by default until the robustness results and camera-specific acceptance limits are established. A quality failure gives REACQUIRE without inference. PASS only means the detector did not flag the image; REVIEW requests human inspection. No automatic machine actuation.

## Station features

- Product-specific model loading with three-entry LRU cache and serialized inference.
- Multiple-image upload processed sequentially, anomaly map/overlay, result and timing.
- SQLite decision history including image SHA-256, model version, quality measurements, score and threshold. Original photos are not persisted by the API.
- Append-only operator review events; machine decision is not overwritten. The UI shows the latest operator verdict.
- Per-product counts, latest 500 records via API, CSV export of latest 10,000 rows.
- Local HTTP endpoints under /station; legacy /inspect remains compatible.

INSPECTAI_REGISTRY and INSPECTAI_HISTORY override the default paths in runs/station. Use only a trusted local workstation; the prototype has no authentication or role-based access, and must not be exposed to a network without security work. Use a single server worker for this prototype. The database is persistent but not tamper-proof; backups, identity verification and retention policy are outside scope.

## Production replay

With the server running and a commissioned product, replay real MVTec test images at a requested cadence, e.g.:

```bash
python -m scripts.replay_line --root data/mvtec --product screw --rate 12 --count 100 --defect-rate 0.05 --queue 20
```

One client worker submits HTTP requests to the actual station, with a bounded waiting queue. Overload is recorded as dropped arrivals; every completed request has a real inspection ID. The CSV records per-part queue and end-to-end delay, decision, inference time and requested ground truth; errors and drops are not counted as completed. Images are sampled with replacement; this is a replay of real photographs, not a physical conveyor or evidence of actual industrial defect prevalence. The requested 5% defect probability is a simulation parameter. Rate 12 is an example, not measured capacity. No model or image files are uploaded to GitHub by commissioning.

## Tests

`python -m pytest -q` includes local API, artifact round-trip, quality gate, history and review integration checks. A small generated fixture is used only for automated tests, not reported as benchmark performance. See [Docker deployment](deployment.md) for container setup. Independent physical validation, authentication and calibrated fusion remain outside the deployed prototype.
