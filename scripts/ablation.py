"""Controlled CPU ablation on real MVTec AD photographs."""
import argparse
import csv
import json
import platform
from collections import defaultdict
from dataclasses import replace, asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from inspectai.data import read_image
from inspectai.model import Config, Detector, patch_score
from scripts.benchmark_mvtec import COUNTS, SOURCE
from scripts.compare_mvtec import fingerprint

CATEGORIES = ("metal_nut", "screw", "grid")
FRACTIONS = (0., .001, .01, .05)
QUANTILES = (.90, .95, .975, .99)
BASE = "baseline"


def split_paths(root, category, seed):
    """Normal fit/calibration; stratified development and retrospective holdout."""
    base = root / category
    normal = sorted((base / "train/good").glob("*.png"))
    rng = np.random.default_rng(seed)
    rng.shuffle(normal)
    n = len(normal) // 5
    groups = defaultdict(list)
    for path in sorted((base / "test").glob("*/*.png")):
        groups[path.parent.name].append(path)
    if (len(normal), len(groups["good"]), sum(len(v) for k, v in groups.items()
            if k != "good")) != COUNTS[category]:
        raise ValueError(f"{category}: incomplete official category")
    dev, hold = [], []
    rng = np.random.default_rng(seed + 1)
    for kind, paths in sorted(groups.items()):
        if len(paths) < 2:
            raise ValueError(f"Too few examples to split {kind}")
        rng.shuffle(paths)
        cut = len(paths) // 2
        dev.extend(paths[:cut])
        hold.extend(paths[cut:])
    return normal[n:], normal[:n], sorted(dev), sorted(hold)


def fit_streaming(model, paths):
    """Uniform global candidate pool, full-patch statistics, bounded RAM.

    Uses the same seeded candidate-pool and greedy k-center idea as Detector.fit.
    Float64 accumulated moments can give slightly different scores.
    """
    if not paths:
        raise ValueError("Empty normal fitting split")
    rng = np.random.default_rng(model.config.seed)
    first = model.extract(read_image(paths[0]), model.config.size)
    per_image = int(np.prod(first.shape[:2]))
    dims = first.shape[-1]
    total = per_image * len(paths)
    count = min(total, max(model.config.bank_size, 4096))
    # Keep the original random order of candidates for seeded k-center.
    indices = rng.choice(total, count, replace=False)
    order = np.argsort(indices)
    ordered = indices[order]
    pool = np.empty((count, dims), np.float32)
    sums = np.zeros(dims, np.float64)
    squares = sums.copy()
    for i, path in enumerate(paths):
        feature = first if i == 0 else model.extract(read_image(path), model.config.size)
        flat = feature.reshape(-1, dims)
        if len(flat) != per_image:
            raise ValueError("Inconsistent patch grid")
        x = flat.astype(np.float64)
        sums += x.sum(axis=0)
        squares += np.einsum("ij,ij->j", x, x)
        lo, hi = np.searchsorted(ordered, [i * per_image, (i + 1) * per_image])
        pool[order[lo:hi]] = flat[ordered[lo:hi] - i * per_image]
    mean = sums / total
    scale = np.sqrt(np.maximum(squares / total - mean ** 2, 0))
    model.mean = mean.astype(np.float32)
    model.scale = np.maximum(scale, 1e-3).astype(np.float32)
    pool = (pool - model.mean) / model.scale
    k = min(model.config.bank_size, count)
    chosen = np.empty(k, dtype=int)
    distance = np.full(count, np.inf)
    idx = int(rng.integers(count))
    for j in range(k):
        chosen[j] = idx
        distance = np.minimum(distance, np.sum((pool - pool[idx]) ** 2, axis=1))
        distance[chosen[:j + 1]] = -1
        idx = int(np.argmax(distance))
    model.bank = pool[chosen]
    model._index()
    return model


def structural_configs(seed, extended=False):
    base = Config(backend="resnet18", seed=seed)
    variants = [
        (BASE, base),
        ("size_256", replace(base, size=256)),
        ("size_384", replace(base, size=384)),
        ("layers_1_2_3", replace(base, layers="1,2,3")),
        ("layers_2", replace(base, layers="2")),
        ("bank_512", replace(base, bank_size=512)),
        ("bank_2048", replace(base, bank_size=2048)),
        ("bank_4096", replace(base, bank_size=4096)),
    ]
    if extended:
        variants.extend([("size_512", replace(base, size=512)),
                         ("bank_8192", replace(base, bank_size=8192))])
    return variants


def read_mask(path, size):
    if path.parent.name == "good":
        return Image.new("L", size)
    mask_path = path.parents[2] / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
    with Image.open(mask_path) as m:
        mask = m.convert("L")
    if mask.size != size or not np.asarray(mask).any():
        raise ValueError(f"Invalid anomaly mask: {mask_path}")
    return mask


def scores_for(model, paths, fractions, *, test=False, pixel=False):
    rows, masks, maps = [], [], []
    for path in paths:
        im = read_image(path)
        start = perf_counter()
        distances = model.distances(im)
        scores = {f: patch_score(distances, f) for f in fractions}
        elapsed = (perf_counter() - start) * 1000
        row = dict(image=f"{path.parent.name}/{path.stem}", kind=path.parent.name,
                   scores=scores, latency_ms=elapsed)
        if test:
            mask = read_mask(path, im.size)
            row["defect_area_fraction"] = float(np.count_nonzero(np.asarray(mask)) /
                                                 (im.width * im.height))
            if pixel:
                # A common evaluation grid prevents comparing different pixel counts.
                shape = (256, 256)
                heat = gaussian_filter(distances, .65).astype(np.float32)
                maps.append(np.asarray(Image.fromarray(heat).resize(
                    shape, Image.Resampling.BILINEAR)).ravel())
                masks.append(np.asarray(mask.resize(shape, Image.Resampling.NEAREST)).ravel() > 0)
        rows.append(row)
    pixel_ap = None
    if pixel:
        truth = np.concatenate(masks)
        if not truth.any():
            raise ValueError("No defect pixels on evaluation grid")
        pixel_ap = float(average_precision_score(truth, np.concatenate(maps)))
    return rows, pixel_ap


def metrics(rows, fraction, threshold):
    y = np.array([r["kind"] != "good" for r in rows])
    score = np.array([r["scores"][fraction] for r in rows])
    pred = score > threshold
    tp, fn = int((y & pred).sum()), int((y & ~pred).sum())
    fp, tn = int((~y & pred).sum()), int((~y & ~pred).sum())
    return dict(auroc=float(roc_auc_score(y, score)),
                ap=float(average_precision_score(y, score)),
                recall=tp / (tp + fn), fpr=fp / (fp + tn),
                tp=tp, fn=fn, fp=fp, tn=tn,
                median_ms=float(np.median([r["latency_ms"] for r in rows])))


def selection_key(row, target_fpr=.10):
    """Prefer feasible candidates; then recall, ranking, lower FPR and latency."""
    feasible = row["fpr"] <= target_fpr
    return (feasible, row["recall"] if feasible else -row["fpr"],
            row["auroc"], -row["fpr"], -row["median_ms"])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, category, validation, final_rows, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.3, 4))
    for row in validation:
        ax.scatter(row["median_ms"], row["auroc"], s=27, color="#4477aa",
                   alpha=.65)
        if row["name"] == BASE or row["selected"]:
            ax.annotate(row["name"], (row["median_ms"], row["auroc"]),
                        xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Median CPU scoring time (ms)", ylabel="Development image AUROC",
           title=f"{category}: model trade-off")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "validation_tradeoff.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for name in ("baseline", "selected"):
        rows = [r for r in final_rows if r["model"] == name]
        fpr, tpr, _ = roc_curve([r["kind"] != "good" for r in rows],
                                 [r["score"] for r in rows])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "--", color=".65", linewidth=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate",
           title=f"{category}: retrospective holdout ROC", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "holdout_roc.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    kinds = sorted({r["kind"] for r in groups if r["kind"] != "good"})
    x = np.arange(len(kinds))
    for i, name in enumerate(("baseline", "selected")):
        vals = [next(r["review_rate"] for r in groups if r["model"] == name
                     and r["kind"] == k) for k in kinds]
        ax.bar(x + (i - .5) * .35, vals, .35, label=name)
    ax.set_xticks(x, kinds, rotation=25, ha="right")
    ax.set(ylabel="Recall", ylim=(0, 1.05), title=f"{category}: recall by defect")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "holdout_defects.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for name, marker in (("baseline", "o"), ("selected", "x")):
        rows = [r for r in final_rows if r["model"] == name and r["kind"] != "good"]
        ax.scatter([100 * r["defect_area_fraction"] for r in rows],
                   [r["score"] / max(r["threshold"], 1e-12) for r in rows],
                   marker=marker, alpha=.65, label=name)
    ax.axhline(1, color=".5", linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="Defect area (% of original image)",
           ylabel="Score / review threshold", title=f"{category}: small defect failures")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "holdout_defect_area.png", dpi=160)
    plt.close(fig)


def run(root, category, out, seed=42, extended=False):
    import torch
    import torchvision
    import sklearn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    fit, cal, dev, hold = split_paths(root, category, seed)
    out.mkdir(parents=True, exist_ok=True)
    split = {name: [p.relative_to(root / category).as_posix() for p in paths]
             for name, paths in (("fit", fit), ("calibration", cal),
                                 ("development", dev), ("holdout", hold))}
    (out / "splits.json").write_text(json.dumps(split, indent=2) + "\n")
    candidates = []
    best = None
    best_model = base_model = None
    with threadpool_limits(limits=2):
        for structural_name, config in structural_configs(seed, extended):
            start = perf_counter()
            model = fit_streaming(Detector(config), fit)
            fit_seconds = perf_counter() - start
            model.distances(read_image(cal[0]))  # warm up
            fractions = FRACTIONS if structural_name == BASE else (.01,)
            cal_rows, _ = scores_for(model, cal, fractions)
            dev_rows, _ = scores_for(model, dev, fractions)
            # One-factor ablation: change aggregation or quantile only on baseline.
            pairs = [(f, .95) for f in fractions]
            if structural_name == BASE:
                pairs += [(.01, q) for q in QUANTILES if q != .95]
                base_model = model
            for f, q in pairs:
                name = structural_name
                if f != .01:
                    name = f"top_{f:g}"
                elif q != .95:
                    name = f"quantile_{q:g}"
                threshold = float(np.quantile([r["scores"][f] for r in cal_rows], q))
                row = dict(name=name, size=config.size, layers=config.layers,
                           bank_size=config.bank_size, top_fraction=f, quantile=q,
                           threshold=threshold, fit_seconds=fit_seconds,
                           bank_bytes=int(model.bank.nbytes),
                           **metrics(dev_rows, f, threshold))
                candidates.append(row)
                if best is None or selection_key(row) > selection_key(best):
                    best, best_model = row, model
                print(category, json.dumps(row), flush=True)
        for row in candidates:
            row["selected"] = row is best
        baseline = next(r for r in candidates if r["name"] == BASE)
        write_csv(out / "development.csv", candidates)
        final_rows, summaries, groups = [], [], []
        # Holdout is evaluated only after selection; no retuning.
        for name, model, chosen in (("baseline", base_model, baseline),
                                    ("selected", best_model, best)):
            f, threshold = chosen["top_fraction"], chosen["threshold"]
            rows, pixel_ap = scores_for(model, hold, (f,), test=True, pixel=True)
            summaries.append(dict(model=name, candidate=chosen["name"],
                                  config=asdict(replace(model.config, top_fraction=f,
                                                      quantile=chosen["quantile"])),
                                  threshold=threshold, pixel_ap_256=pixel_ap,
                                  **metrics(rows, f, threshold)))
            for row in rows:
                score = row["scores"][f]
                final_rows.append(dict(model=name, image=row["image"], kind=row["kind"],
                                       defect_area_fraction=row["defect_area_fraction"],
                                       score=score, threshold=threshold,
                                       review=score > threshold, latency_ms=row["latency_ms"]))
            for kind in sorted({r["kind"] for r in rows}):
                subset = [r for r in final_rows if r["model"] == name and r["kind"] == kind]
                reviews = sum(r["review"] for r in subset)
                groups.append(dict(model=name, kind=kind, images=len(subset), reviews=reviews,
                                   review_rate=reviews / len(subset)))
    write_csv(out / "holdout_predictions.csv", final_rows)
    write_csv(out / "holdout_by_defect.csv", groups)
    figures(out, category, candidates, final_rows, groups)
    report = dict(category=category, dataset="MVTec AD", source=SOURCE,
                  dataset_sha256=fingerprint(root, category), seed=seed,
                  split_counts={k: len(v) for k, v in split.items()},
                  selection="development FPR <= 10%; maximize recall, then AUROC, lower FPR and latency; otherwise minimize FPR",
                  holdout_status="retrospective subset of previously benchmarked official test",
                  extended=extended, threads=2, python=platform.python_version(),
                  versions=dict(torch=torch.__version__, torchvision=torchvision.__version__,
                                sklearn=sklearn.__version__, numpy=np.__version__),
                  selected=best["name"], holdout=summaries)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [f"# {category}: ablation", "", f"Selected on development: **{best['name']}**.",
             "", "Retrospective holdout (not an independent external test).",
             "", "| Model | AUROC | Recall | FPR | Pixel AP (256) | CPU median (ms) |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['model']} | {row['auroc']:.3f} | {row['recall']:.1%} | "
                     f"{row['fpr']:.1%} | {row['pixel_ap_256']:.3f} | {row['median_ms']:.1f} |")
    lines += ["", "![Development trade-off](validation_tradeoff.png)", "",
              "![Holdout ROC](holdout_roc.png)", "", "![Recall by defect](holdout_defects.png)",
              "", "![Score versus defect area](holdout_defect_area.png)", "",
              "[All development results](development.csv) · [Per-image holdout predictions](holdout_predictions.csv) · [Split manifest](splits.json)"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--category", choices=CATEGORIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extended", action="store_true", help="Also test 512 px and bank size 8192")
    args = parser.parse_args()
    run(args.root, args.category, args.output, args.seed, args.extended)


if __name__ == "__main__":
    main()
