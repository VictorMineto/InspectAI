"""Fixed-config architecture comparison on previously examined MVTec AD data."""
import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from inspectai.data import read_image
from inspectai.model import Config, Detector
from inspectai.patchcore import PatchCore, PatchCoreConfig
from inspectai.texture import multiscale_texture
from scripts.ablation import CATEGORIES, split_paths, fit_streaming, read_mask, write_csv
from scripts.compare_mvtec import fingerprint
from scripts.benchmark_mvtec import SOURCE

METHODS = ("resnet18", "multiscale_texture", "patchcore")
LABELS = {"resnet18": "ResNet-18", "multiscale_texture": "Multiscale texture",
          "patchcore": "PatchCore CPU"}


def summarize(rows, threshold):
    y = np.array([r["kind"] != "good" for r in rows])
    scores = np.array([r["score"] for r in rows])
    pred = scores > threshold
    tp, fn = int((y & pred).sum()), int((y & ~pred).sum())
    fp, tn = int((~y & pred).sum()), int((~y & ~pred).sum())
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return dict(image_auroc=float(roc_auc_score(y, scores)),
                image_ap=float(average_precision_score(y, scores)),
                recall=tp/(tp+fn), fpr=fp/(fp+tn),
                tp=tp, fn=fn, fp=fp, tn=tn,
                oracle_recall_at_10pct_fpr=float(tpr[fpr <= .1].max()),
                median_ms=float(np.median([r["latency_ms"] for r in rows])),
                p95_ms=float(np.percentile([r["latency_ms"] for r in rows],95)))


def build(method, fit, seed):
    if method == "patchcore":
        model = PatchCore(PatchCoreConfig(seed=seed))
        model.fit((read_image(p) for p in fit), count=len(fit))
        config = asdict(model.config)
    else:
        config = Config(backend="resnet18" if method == "resnet18" else "texture",
                        size=192 if method == "resnet18" else 224,
                        bank_size=1024 if method == "resnet18" else 2048,
                        seed=seed)
        model = Detector(config)
        if method == "multiscale_texture":
            model.extract = multiscale_texture
        fit_streaming(model, fit)
        config = asdict(config)
        if method == "multiscale_texture":
            config["extractor"] = "multiscale_texture"
    return model, config


def heat_at_256(heat):
    return np.asarray(Image.fromarray(np.asarray(heat,dtype=np.float32)).resize(
        (256,256), Image.Resampling.BILINEAR))


def run(root, category, out, seed=42):
    import torch, torchvision, sklearn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    fit, cal, dev, hold = split_paths(root, category, seed)
    # Fixed methods, no selection from previously examined test images.
    test = sorted(dev + hold)
    hold_set = set(hold)
    out.mkdir(parents=True, exist_ok=True)
    split = {k: [p.relative_to(root/category).as_posix() for p in v]
             for k,v in (("fit",fit),("calibration",cal),("development",dev),("holdout",hold))}
    (out/"splits.json").write_text(json.dumps(split,indent=2)+"\n")
    rows, results, groups, examples = [], [], [], {}
    # Preselect one real defect per type lexicographically, not by performance.
    example_paths = {}
    for p in test:
        if p.parent.name != "good":
            example_paths.setdefault(p.parent.name, p)
    with threadpool_limits(limits=2):
        for method in METHODS:
            start = perf_counter()
            model, config = build(method, fit, seed)
            fit_seconds = perf_counter()-start
            model.predict(read_image(cal[0]))
            cal_scores, cal_pixels = [], []
            for p in cal:
                score, heat = model.predict(read_image(p))
                cal_scores.append(score)
                cal_pixels.append(heat_at_256(heat).ravel())
            threshold = float(np.quantile(cal_scores,.95))
            scale = max(float(np.quantile(np.concatenate(cal_pixels),.99)),1e-12)
            current, masks, maps = [], [], []
            for p in test:
                im = read_image(p)
                start = perf_counter()
                score, heat = model.predict(im)
                elapsed = (perf_counter()-start)*1000
                mask = read_mask(p,im.size)
                mask256 = np.asarray(mask.resize((256,256),Image.Resampling.NEAREST))>0
                heat256 = heat_at_256(heat)
                if not np.isfinite(score) or not np.isfinite(heat256).all():
                    raise ValueError("Nonfinite prediction")
                masks.append(mask256.ravel())
                maps.append(heat256.ravel())
                kind = p.parent.name
                row = dict(method=method,image=f"{kind}/{p.stem}",kind=kind,
                           split="holdout" if p in hold_set else "development",
                           score=float(score),threshold=threshold,review=bool(score>threshold),
                           defect_area_fraction=float(np.count_nonzero(np.asarray(mask))/(im.width*im.height)),
                           latency_ms=elapsed)
                current.append(row)
                if example_paths.get(kind)==p:
                    examples.setdefault(kind,{"image":np.asarray(im.resize((256,256))),
                                              "mask":mask256})[method]=heat256/scale
            y, s = np.concatenate(masks), np.concatenate(maps)
            summary = summarize(current, threshold)
            summary.update(method=method,config=config,threshold=threshold,
                           pixel_auroc_256=float(roc_auc_score(y,s)),
                           pixel_ap_256=float(average_precision_score(y,s)),
                           bank_bytes=int(model.bank.nbytes),fit_seconds=fit_seconds,
                           n_fit=len(fit),n_calibration=len(cal),n_test=len(test),
                           retrospective_holdout=summarize([r for r in current if r["split"]=="holdout"],threshold))
            results.append(summary)
            rows.extend(current)
            for kind in sorted({r["kind"] for r in current}):
                rr=[r for r in current if r["kind"]==kind]
                groups.append(dict(method=method,kind=kind,images=len(rr),reviews=sum(r["review"] for r in rr),
                                   review_rate=sum(r["review"] for r in rr)/len(rr)))
            print(category,method,json.dumps(summary,allow_nan=False),flush=True)
            del model, masks, maps, y, s
    write_csv(out/"predictions.csv",rows)
    write_csv(out/"by_defect.csv",groups)
    report=dict(category=category,dataset="MVTec AD",source=SOURCE,
                dataset_sha256=fingerprint(root,category),seed=seed,
                status="exploratory comparison on previously examined official test; no fresh blind evaluation",
                quantile=.95,threads=2,python=platform.python_version(),platform=platform.platform(),
                versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,
                              sklearn=sklearn.__version__,numpy=np.__version__),models=results)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    figures(out,category,rows,results,groups,examples)
    lines=[f"# {category}: architecture comparison","",
           "Exploratory results on the previously examined official test split. Thresholds fixed on normal calibration images.","",
           "| Method | Image AUROC | Recall | FPR | Pixel AP | Median CPU ms |",
           "|---|---:|---:|---:|---:|---:|"]
    for m in results:
        lines.append(f"| {LABELS[m['method']]} | {m['image_auroc']:.3f} | {m['recall']:.1%} | {m['fpr']:.1%} | {m['pixel_ap_256']:.3f} | {m['median_ms']:.1f} |")
    lines += ["","![ROC](roc.png)","","![Recall by defect](defects.png)","","![Anomaly maps](maps.jpg)",
              "","Photos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0. Maps use each model's normal calibration pixel Q99 scale.",
              "","[Metrics](metrics.json) · [Predictions](predictions.csv) · [Splits](splits.json)"]
    (out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def figures(out,category,rows,results,groups,examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig,ax=plt.subplots(figsize=(6,4.4))
    for method in METHODS:
        rr=[r for r in rows if r["method"]==method]
        fpr,tpr,_=roc_curve([r["kind"]!="good" for r in rr],[r["score"] for r in rr])
        m=next(m for m in results if m["method"]==method)
        ax.plot(fpr,tpr,label=f"{LABELS[method]} ({m['image_auroc']:.3f})")
        ax.scatter(m["fpr"],m["recall"],s=35)
    ax.plot([0,1],[0,1],"--",color=".65",linewidth=1)
    ax.set(xlabel="False-positive rate",ylabel="Recall",title=f"{category}: image ROC",
           xlim=(0,1),ylim=(0,1.02))
    ax.legend(frameon=False,loc="lower right"); fig.tight_layout()
    fig.savefig(out/"roc.png",dpi=160); plt.close(fig)
    kinds=sorted({r["kind"] for r in groups if r["kind"]!="good"})
    x=np.arange(len(kinds)); fig,ax=plt.subplots(figsize=(7,4.3))
    for i,method in enumerate(METHODS):
        vals=[next(r["review_rate"] for r in groups if r["method"]==method and r["kind"]==k) for k in kinds]
        ax.bar(x+(i-1)*.25,vals,.25,label=LABELS[method])
    ax.set_xticks(x,kinds,rotation=25,ha="right")
    ax.set(ylabel="Recall",ylim=(0,1.05),title=f"{category}: defect type")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(out/"defects.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(len(examples),5,figsize=(10,2.1*len(examples)),squeeze=False)
    for i,(kind,e) in enumerate(sorted(examples.items())):
        for j,key in enumerate(("image","mask",*METHODS)):
            ax=axes[i,j]
            if key=="image": ax.imshow(e[key])
            elif key=="mask": ax.imshow(e[key],cmap="gray",vmin=0,vmax=1)
            else:
                ax.imshow(e["image"])
                ax.imshow(e[key],cmap="inferno",vmin=0,vmax=2,alpha=.6)
            ax.set_xticks([]); ax.set_yticks([])
            if j==0: ax.set_ylabel(kind.replace("_"," "))
            if i==0: ax.set_title(("Image","Mask",*[LABELS[m] for m in METHODS])[j],fontsize=9)
    fig.tight_layout(); fig.savefig(out/"maps.jpg",dpi=130); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--category",choices=CATEGORIES,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    run(a.root,a.category,a.output,a.seed)


if __name__=="__main__":
    main()
