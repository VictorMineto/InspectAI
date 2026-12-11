# Recorded inspection station demonstration

Actual browser screenshots of the Docker-hosted station, using the first normal and first defective test photographs by sorted path. No predictions are mocked.

[Normal inspection](normal.png) · [Defective inspection](inspection.png) · [History](history.png)

| Image | Dataset label | Detector decision | Inference ms |
|---|---|---|---:|
| good/000.png | CONFORMING | PASS | 151.3 |
| bent/000.png | DEFECTIVE | REVIEW | 159.7 |

The operator review demonstrates the review endpoint using the dataset annotation, not an independent human inspection.
Photos: MVTec Software GmbH, CC BY-NC-SA 4.0. [Recorded responses](observations.json).

## Paced replay

25/30 requests completed; 5 dropped, 0 errors; achieved 2.49 completed requests/s including queue drain. See [measurements](replay.csv). This is a local CI replay, not factory throughput.
