# Interview guide

## 60-second explanation

InspectAI is a visual quality-control prototype for products with few labeled defects. I fit a reference memory bank from normal photographs and compare local features in new photographs with their nearest normal reference. This gives both an anomaly score and a heatmap for human inspection. I compared classical multiscale texture features, frozen ResNet-18 and CPU-oriented PatchCore on 15 MVTec AD categories. PatchCore increased macro recall from 69.8% to 90.4%, with a false-positive rate of 16.6%. I also built a smaller PatchCore variant that reduces mean category median CPU prediction time from 172.1 to 117.5 ms, at a 0.3-point AUROC cost. Finally, I connected the models to a Docker-hosted FastAPI station with product-specific models, SQLite traceability and operator review. The major remaining limitation is acquisition robustness: simulated blur and rotation can make almost every part appear abnormal.

## Technical discussion

| Question | Answer |
|---|---|
| Why anomaly detection instead of supervised classification? | Defects may be scarce and their appearance variable. The feature reference uses only normal images; labeled defects are used for retrospective evaluation and some development comparisons. |
| What does training mean? | Frozen feature extraction, normal patch bank construction, coreset selection and threshold calibration; no fine-tuning of the CNN. |
| How does PatchCore differ from the baseline? | Wide ResNet-50-2, local 3x3 patches, pooled embeddings, projected greedy coreset and maximum distance reweighting rather than mean top 1%. It is a CPU-oriented implementation, not an exact paper reproduction. |
| Why measure AUROC and recall separately? | AUROC measures ranking across thresholds; recall/FPR measure actual decisions at a fixed threshold. Screw texture had good ranking but poor calibration transfer. |
| Why not always use the compact model? | Its average AUROC is close to the reference, but category-specific recall and false alerts vary. The speed choice is made on a previously examined development split, not by claiming universal dominance. |
| Is the prototype industrially validated? | No. Previously examined MVTec images, small calibration sets and simulated perturbations cannot establish performance on independent production lots. |
| Why is the HTTP throughput lower than inference speed? | Image decoding, heatmap/overlay encoding, HTTP transfer, logging and queueing add latency. Measured end-to-end replay is more relevant to sizing the station than isolated inference time. |

## Verified demonstration

The [Docker integration run](https://github.com/VictorMineto/InspectAI/actions/runs/48840355889) succeeded: container build, model commissioning, real browser inspections, operator review, HTTP replay and persistence after restart.

At 5 offered requests/s, 28 of 30 requests completed, 2 were dropped, none errored, and observed completion throughput was 2.94 requests/s including queue drain. For the completed requests, median inference was 42.7 ms, median end-to-end time 2191.7 ms, and p95 end-to-end time 3681.6 ms. Queueing dominates this overloaded run. These figures describe a small CI replay, not a capacity guarantee. One defective arrival was among the dropped requests; do not omit drops from any operational evaluation.

[Original replay measurements](../assets/demo/replay.csv) · [Full benchmark](../assets/industrial/README.md)

## Next engineering priorities

Profile response encoding and image transport separately from model inference, add a score-only streaming endpoint, validate the acquisition gate on independent normal and defective photographs, and collect independent production-like lots for calibration and final evaluation. Do not equate PASS with certified conformity.
