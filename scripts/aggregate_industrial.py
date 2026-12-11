"""Validate all 15 reports and render cross-category figures."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean

from scripts.benchmark_mvtec import COUNTS
from inspectai.robustness import CONDITIONS
from scripts.industrial_benchmark import METHODS


def aggregate(source,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; stress=[]; target=[]; choices=[]
    historical_path=Path("assets/mvtec_full/metrics.json")
    historical={r["category"]:r["sha256"] for r in json.loads(historical_path.read_text())["reports"]} if historical_path.is_file() else {}
    for cat,counts in COUNTS.items():
        src=source/f"industrial-{cat}"
        report=json.loads((src/"metrics.json").read_text())
        if report["category"]!=cat or report["n_test"]!=sum(counts[1:]) or report["n_fit"]+report["n_calibration"]!=counts[0]:
            raise ValueError(f"Incomplete category: {cat}")
        if cat in historical and report["dataset_sha256"]!=historical[cat]:
            raise ValueError(f"Dataset fingerprint changed: {cat}")
        if not set(METHODS)<=set(m["method"] for m in report["models"]) or len(report["models"])!=11:
            raise ValueError(f"Missing methods: {cat}")
        if report["conditions"]!=list(CONDITIONS):
            raise ValueError("Missing conditions")
        with (src/"robustness.csv").open(newline="") as f:
            sr=list(csv.DictReader(f))
        expected=set(m["method"] for m in report["models"])
        if report["selected_target"]:
            expected.add(report["selected_target"]["method"])
        if {(r["method"],r["condition"]) for r in sr}!={(m,c) for m in expected for c in CONDITIONS}:
            raise ValueError(f"Incomplete robustness: {cat}")
        if any(int(r["n_images"])!=report["n_holdout"] for r in sr):
            raise ValueError(f"Unpaired robustness population: {cat}")
        for m in report["models"]:
            if m["tp"]+m["fn"]!=counts[2] or m["fp"]+m["tn"]!=counts[1]:
                raise ValueError(f"Confusion count mismatch: {cat}")
            rows.append(dict(category=cat,**{k:m[k] for k in ("method","image_auroc","recall","fpr","pixel_ap_256","median_ms","p95_ms","bank_bytes")}))
        stress.extend(dict(category=cat,**r) for r in sr)
        if report["selected_target"]:
            m=report["selected_target"]
            target.append(dict(category=cat,method=m["method"],n_calibration=report["target_normals"],
                               recall=m["holdout"]["recall"],fpr=m["holdout"]["fpr"],auroc=m["holdout"]["image_auroc"]))
        choices.append((cat,report["selected_fast"],report["target_status"]))
        shutil.copytree(src,out/cat,dirs_exist_ok=True)
        (out/cat/"README.md").write_text(f"# {cat}\n\nExploratory results on previously examined images.\n\n![Accuracy and latency](latency.png)\n\n![Robustness](robustness.png)\n\n![Clean anomaly maps](maps.jpg)\n\nPhotos and masks: MVTec Software GmbH, CC BY-NC-SA 4.0.\n\n[Metrics](metrics.json) · [Predictions](predictions.csv) · [Robustness](robustness.csv)\n")
    def write(name,data):
        if not data:return
        with (out/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write("per_category.csv",rows);write("robustness.csv",stress);write("target_selected.csv",target)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    fig,ax=plt.subplots(figsize=(10,5))
    cats=list(COUNTS);x=np.arange(len(cats))
    for i,method in enumerate(METHODS):
        vals=[next(r["recall"] for r in rows if r["category"]==cat and r["method"]==method) for cat in cats]
        ax.bar(x+(i-2)*.16,vals,.16,label=method)
    ax.set_xticks(x,cats,rotation=45,ha="right");ax.set(ylabel="Recall at fixed source threshold",ylim=(0,1.05))
    ax.legend(frameon=False,ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out/"recall.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    lines=["# Full measured industrial benchmark","","All 15 categories; exploratory results, not independent validation.","",
           "| Method | Macro image AUROC | Macro recall | Macro FPR | Mean category median CPU ms |",
           "|---|---:|---:|---:|---:|"]
    for method in dict.fromkeys(r["method"] for r in rows):
        rr=[r for r in rows if r["method"]==method]
        au,rec,fp,ms=(mean(r[k] for r in rr) for k in ("image_auroc","recall","fpr","median_ms"))
        lines.append(f"| {method} | {au:.3f} | {rec:.1%} | {fp:.1%} | {ms:.1f} |")
        if method in METHODS:
            ax.scatter(ms,au,label=method,s=35)
    ax.set(xlabel="Mean of category median CPU times (ms)",ylabel="Macro image AUROC")
    ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/"latency.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for method in METHODS:
        for ax,metric in zip(axes,("recall","fpr")):
            vals=[mean(float(r[metric]) for r in stress if r["method"]==method and r["condition"]==c) for c in CONDITIONS]
            ax.plot(range(len(CONDITIONS)),vals,marker="o",ms=3,label=method)
            ax.set(ylabel=f"Macro {metric}",ylim=(0,1.02))
    axes[0].legend(frameon=False,ncol=3,fontsize=8)
    axes[-1].set_xticks(range(len(CONDITIONS)),CONDITIONS,rotation=35,ha="right")
    fig.tight_layout();fig.savefig(out/"robustness.png",dpi=170);plt.close(fig)
    lines += ["","![Recall by category](recall.png)","","![Accuracy/latency](latency.png)","","![Stress comparison](robustness.png)","",
              "Fusion times are sums of branch timings; macro averages give each product equal weight.","",
              "| Product | Development-selected speed variant | Target-normal calibration |","|---|---|---|"]
    lines += [f"| [{cat}]({cat}/README.md) | {fast or 'unavailable'} | {status} |" for cat,fast,status in choices]
    lines += ["","[All clean metrics](per_category.csv) · [Stress metrics](robustness.csv) · [Target-selected holdout](target_selected.csv) · [Protocol](../../docs/industrial.md)"]
    (out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();aggregate(a.input,a.output)


if __name__=="__main__":main()
