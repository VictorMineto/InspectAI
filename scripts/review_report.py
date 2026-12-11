"""Summarise the operating point of a paired MVTec benchmark."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import NormalDist


def interval(k, n):
    """Wilson interval for one binomial proportion, conditional on the fitted model."""
    z = NormalDist().inv_cdf(0.975)
    centre = (k + z*z/2) / (n + z*z)
    radius = z * (k*(1-k/n) + z*z/4)**0.5 / (n + z*z)
    return f"{100*k/n:.1f}% ({100*(centre-radius):.1f}–{100*(centre+radius):.1f}%)"


def build(folder):
    report = json.loads((folder / "metrics.json").read_text())
    with (folder / "predictions.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    lines = [f"# Inspection review for {report['category']}", "",
             "Every row uses the official test split and the threshold fixed on normal calibration images.",
             "", "| Extractor | Defects flagged (95% interval) | Normal parts flagged (95% interval) | Reviews |",
             "|---|---:|---:|---:|"]
    for model in report["models"]:
        (tn, fp), (fn, tp) = model["confusion"]
        lines.append(f"| {model['backend']} | {tp}/{tp+fn} · {interval(tp,tp+fn)} | {fp}/{fp+tn} · {interval(fp,fp+tn)} | {tp+fp}/{report['n_test']} |")
    lines += ["", "Wilson intervals describe sampling uncertainty within this benchmark. Production lots may have different defect types and imaging conditions.",
              "", "## Errors by defect type", "",
              "| Extractor | Test group | Images | Sent for review | Passed |", "|---|---|---:|---:|---:|"]
    groups = Counter((r["backend"], r["defect_type"], r["review"]) for r in rows)
    for backend, kind in sorted({(b,k) for b,k,_ in groups}):
        called = groups[backend,kind,"True"]
        passed = groups[backend,kind,"False"]
        lines.append(f"| {backend} | {kind} | {called+passed} | {called} | {passed} |")
    lines += ["", "## Missed defects with ResNet-18", ""]
    missed = [r["image"] for r in rows if r["backend"] == "resnet18" and r["defect_type"] != "good" and r["review"] == "False"]
    lines.append(", ".join(f"`{name}`" for name in missed) or "All defective test images were flagged.")
    lines += ["", "## What would the review queue look like?", "",
              "Illustrative workload for 1,000 parts with a hypothetical 1% defect prevalence. This calculation holds the observed detection and false-alarm rates fixed. Actual workload requires consecutive production samples.", "",
              "| Extractor | Expected true alerts | Expected false alerts | Expected missed defects |", "|---|---:|---:|---:|"]
    for model in report["models"]:
        (tn, fp), (fn, tp) = model["confusion"]
        lines.append(f"| {model['backend']} | {10*tp/(tp+fn):.1f} | {990*fp/(tn+fp):.1f} | {10*fn/(tp+fn):.1f} |")
    lines += ["", "[Image decisions and scores](predictions.csv) · [Benchmark configuration and metrics](metrics.json)"]
    (folder / "review.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
