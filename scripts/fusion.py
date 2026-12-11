"""Replay paired architecture scores: target-normal calibration and late fusion.

No fitting of feature extractors, no test-label threshold optimization.
The target calibration images are the normal development images from stage 1.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

CATEGORIES = ("metal_nut", "screw", "grid")
WEIGHTS = {"texture": 1., "patchcore": 0., "fusion_25_texture": .25,
           "fusion_50_texture": .5, "fusion_75_texture": .75, "fusion_max": None}


def normalized_score(texture, patchcore, weight):
    if weight is None:
        return np.maximum(texture, patchcore)
    return weight * texture + (1 - weight) * patchcore


def calibration_threshold(scores, alpha=.1):
    """Finite-sample split-conformal upper order statistic.

    Strict score > threshold; marginal FPR guarantee only under exchangeability
    for a fixed scoring function. Refuse an unsupported finite threshold.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError("Invalid normal calibration scores or alpha")
    k = math.ceil((len(x) + 1) * (1 - alpha))
    if k > len(x):
        raise ValueError("Too few calibration images for this alpha")
    return float(np.sort(x)[k-1]), k


def load_pairs(path):
    paired = {}
    thresholds = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            method = row["method"]
            if method not in ("patchcore", "multiscale_texture"):
                continue
            score, threshold = float(row["score"]), float(row["threshold"])
            if not np.isfinite([score, threshold]).all() or threshold <= 0:
                raise ValueError("Invalid score or source threshold")
            if thresholds.setdefault(method, threshold) != threshold:
                raise ValueError("Inconsistent source threshold")
            image = row["image"]
            pair = paired.setdefault(image, dict(image=image, kind=row["kind"], split=row["split"]))
            if (pair["kind"], pair["split"]) != (row["kind"], row["split"]) or method in pair:
                raise ValueError("Unpaired or duplicate prediction")
            if row["split"] not in ("development", "holdout"):
                raise ValueError("Invalid split")
            pair[method] = score / threshold
    rows = sorted(paired.values(), key=lambda r:r["image"])
    if not rows or any(not {"multiscale_texture", "patchcore"} <= r.keys() for r in rows):
        raise ValueError("Missing paired score")
    return rows, thresholds


def metrics(rows, threshold):
    y = np.array([r["kind"] != "good" for r in rows], dtype=bool)
    scores = np.array([r["score"] for r in rows])
    pred = scores > threshold
    tp, fn = int((y & pred).sum()), int((y & ~pred).sum())
    fp, tn = int((~y & pred).sum()), int((~y & ~pred).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp/(tp+fn),
                fpr=fp/(fp+tn), auroc=float(roc_auc_score(y,scores)))


def evaluate(path):
    pairs, source = load_pairs(path)
    output, predictions = [], []
    for name, weight in WEIGHTS.items():
        scores = [dict(r, score=float(normalized_score(r["multiscale_texture"],
                                                      r["patchcore"], weight))) for r in pairs]
        dev = [r for r in scores if r["split"]=="development"]
        hold = [r for r in scores if r["split"]=="holdout"]
        normal = [r["score"] for r in dev if r["kind"]=="good"]
        threshold, k = calibration_threshold(normal)
        result = dict(method=name, weight_texture=weight, threshold=threshold,
                      n_calibration=len(normal), order_statistic=k,
                      development=metrics(dev,threshold), holdout=metrics(hold,threshold))
        if name in ("texture","patchcore"):
            result["source_holdout"]=metrics(hold,1.)
        output.append(result)
        for r in scores:
            predictions.append(dict(method=name,image=r["image"],kind=r["kind"],
                                    split=r["split"],score=r["score"],threshold=threshold,
                                    review=r["score"]>threshold))
    # Selection sees only development; the development normals are also calibration
    # images, so its FPR is not an independent estimate. Prefer single models on ties.
    selected = max(output, key=lambda r:(r["development"]["recall"],
                                       r["development"]["auroc"],
                                       r["method"] in ("texture","patchcore")))
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_thresholds=source, alpha=.1, selected=selected["method"],
                candidates=output), predictions


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, category, report, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    chosen=report["selected"]
    fig,ax=plt.subplots(figsize=(6,4))
    for name in dict.fromkeys(("texture","patchcore",chosen)):
        rr=[r for r in predictions if r["method"]==name and r["split"]=="holdout"]
        fpr,tpr,_=roc_curve([r["kind"]!="good" for r in rr],[r["score"] for r in rr])
        ax.plot(fpr,tpr,label=name)
        m=next(r["holdout"] for r in report["candidates"] if r["method"]==name)
        ax.scatter(m["fpr"],m["recall"],s=35)
    ax.plot([0,1],[0,1],"--",color=".6")
    ax.set(xlabel="False-positive rate",ylabel="Recall",title=f"{category}: retrospective ROC")
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/"roc.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    rr=[r for r in predictions if r["method"]==chosen]
    groups=[("development normal",[r["score"] for r in rr if r["split"]=="development" and r["kind"]=="good"]),
            ("holdout normal",[r["score"] for r in rr if r["split"]=="holdout" and r["kind"]=="good"]),
            ("holdout defective",[r["score"] for r in rr if r["split"]=="holdout" and r["kind"]!="good"])]
    ax.boxplot([v for _,v in groups],tick_labels=[k for k,_ in groups],showfliers=True)
    threshold=next(r["threshold"] for r in report["candidates"] if r["method"]==chosen)
    ax.axhline(threshold,linestyle="--",color="#a33",label="Target-normal threshold")
    ax.set(ylabel="Normalized anomaly score",title=f"{category}: {chosen}")
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/"scores.png",dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("assets/architecture"))
    p.add_argument("--output",type=Path,default=Path("runs/fusion"))
    p.add_argument("--category",choices=CATEGORIES)
    args=p.parse_args()
    for category in (args.category,) if args.category else CATEGORIES:
        out=args.output/category
        out.mkdir(parents=True,exist_ok=True)
        report,predictions=evaluate(args.input/category/"predictions.csv")
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        write_csv(out/"predictions.csv",predictions)
        figures(out,category,report,predictions)
        print(category,report["selected"],flush=True)


if __name__=="__main__":
    main()
