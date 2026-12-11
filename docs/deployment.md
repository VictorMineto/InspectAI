# Local Docker deployment

Install Docker with Compose v2. Extract the original MVTec AD category directories into `data/mvtec` (see [dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)). The Docker image contains Python 3.11, CPU PyTorch 2.5.1 and torchvision 0.20.1. Other dependencies retain the project's version ranges; this is not a fully locked or certified production image.

```bash
docker compose build
docker compose run --rm station python -m scripts.commission --root /data/mvtec --registry /state/registry.json --product metal_nut --method patchcore
docker compose up -d
```

The reference PatchCore configuration is the main deployment model. On the full retrospective metal nut test its recall was 98.9%, FPR 4.5% and median CPU prediction 162.3 ms in the benchmark environment. These are not Docker end-to-end times. Commission additional products by repeating the command with the desired category and method, then restart the station. Previously commissioned compact/light artifacts are historical: recommission those products with PatchCore before restarting, or use a new registry and state volume. Existing historical benchmark files are retained. The quality gate is optional and disabled by default; see [station details](station.md). The source normal Q95 calibration is used; fusion and target-domain calibration are not deployed.

Open http://127.0.0.1:8000/station. The service binds to loopback on the host. A single non-root container user runs one API worker; the dataset is mounted read-only. Named volumes preserve model registry, model artifacts, SQLite history and cached pretrained weights. Internet is required for the initial image build and first download of backbone weights.

```bash
docker compose logs -f station
docker compose restart station
docker compose down
```

Do not use `docker compose down -v` unless you intend to delete model artifacts, history and cached weights. For local backup, stop the service before copying its SQLite database and registry/model directory. The API has no authentication and must not be exposed outside a trusted local workstation.

## Reproducible demonstration

```bash
python -m pip install playwright Pillow
python -m playwright install chromium
python -m scripts.capture_station --root data/mvtec --product metal_nut --output runs/demo_capture
docker compose exec station python -m scripts.replay_line --root /data/mvtec --product metal_nut --rate 5 --count 30 --defect-rate 0.1 --queue 10 --output /state/replay.csv
docker compose cp station:/state/replay.csv runs/replay.csv
```

The capture script performs actual browser uploads, waits for real model responses and records the human-review workflow using the benchmark label as the demo verdict. It saves static screenshots from the actual browser, not mockups. The GitHub Actions deployment workflow builds the image, commissions the metal nut model, starts the station, captures the UI, replays photographs and checks persistence after restart. Only successful runs publish static captures and a measured replay report. See [demo status](../assets/demo/README.md).

This is a research workstation prototype, not a production-ready quality-control appliance. Authentication, operational monitoring, validated camera-quality thresholds, independent factory lots and safety/quality certification remain outside the scope.
