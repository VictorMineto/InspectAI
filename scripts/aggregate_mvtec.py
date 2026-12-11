"""Publish only a complete, validated 15-category benchmark."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.benchmark_mvtec import COUNTS, BACKENDS, KEYS

START="<!-- FULL_MVTEC_START -->"
END="<!-- FULL_MVTEC_END -->"

def aggregate(root, output, readme=None):
    reports=[]
    for category, expected in COUNTS.items():
        folder=root/category
        r=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        if r["category"]!=category or (r["n_train"]+r["n_calibration"],r["n_good"],r["n_defective"])!=expected:
            raise ValueError(f"Invalid report: {category}")
        if r["n_test"]!=sum(expected[1:]) or [m["backend"] for m in r["models"]]!=list(BACKENDS):
            raise ValueError(f"Invalid test split or backends: {category}")
        for m in r["models"]:
            if not all(np.isfinite(m[k]) for k in KEYS): raise ValueError("Non-finite metrics")
            if sum(map(sum,m["confusion"]))!=r["n_test"]: raise ValueError("Invalid confusion matrix")
        reports.append(r)
    for k in ("size","bank_size","seed","quantile","threads","source"):
        if len({r[k] for r in reports})!=1: raise ValueError(f"Inconsistent {k}")
    averages={b:{k:float(np.mean([r["models"][i][k] for r in reports])) for k in KEYS} for i,b in enumerate(BACKENDS)}
    output.mkdir(parents=True,exist_ok=True)
    summary=dict(dataset="MVTec AD",categories=len(reports),total_train=sum(r["n_train"]+r["n_calibration"] for r in reports),
        total_fit=sum(r["n_train"] for r in reports),total_calibration=sum(r["n_calibration"] for r in reports),
        total_test=sum(r["n_test"] for r in reports),macro_average=averages,reports=reports)
    if (summary["total_train"],summary["total_test"])!=(3629,1725): raise ValueError("Invalid overall counts")
    (output/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (output/"per_category.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["category","backend","n_test",*KEYS])
        writer.writeheader()
        for r in reports:
            for m in r["models"]: writer.writerow(dict(category=r["category"],backend=m["backend"],n_test=r["n_test"],**{k:m[k] for k in KEYS}))
    for i in range(3):
        cats=list(COUNTS)[i*5:(i+1)*5]
        images=[]
        for cat in cats:
            with Image.open(root/cat/"comparison.jpg") as im: images.append(im.convert("RGB"))
        canvas=Image.new("RGB",(max(im.width for im in images),sum(im.height for im in images)),"#101b2a")
        y=0
        for im in images: canvas.paste(im,(0,y)); y+=im.height
        canvas.save(output/f"gallery_{i+1}.jpg",quality=91,optimize=True)
    a,b=(averages[k] for k in BACKENDS)
    pct=lambda x:f"{100*x:.2f}%"
    lines=[
        f"**{summary['total_test']:,} official test images across all 15 categories.** {summary['total_fit']:,} normal fitting images and {summary['total_calibration']:,} independent normal calibration images.",
        "",
        "| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU latency* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label,m in (("Classical texture",a),("Frozen ResNet-18",b)):
        lines.append("| "+label+" | "+" | ".join(pct(m[k]) for k in ("image_auroc","pixel_auroc","pixel_ap","precision","recall","f1"))+f" | {m['median_inference_ms']:.2f} ms |")
    lines += ["",f"ResNet-18 vs texture: **{100*(b['image_auroc']-a['image_auroc']):+.2f} pp** image AUROC and **{100*(b['pixel_ap']-a['pixel_ap']):+.2f} pp** pixel AP.",
        "", "*Unweighted mean across categories of each category's median CPU inference time. Other metrics are unweighted category means; timings come from separate runners and exclude I/O and overlays.*",
        "", "### Category-level comparison", "",
        "| Category | Test n | Image AUROC (texture / deep) | Pixel AUROC (texture / deep) | Pixel AP (texture / deep) | F1 (texture / deep) |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in reports:
        x,y=r["models"]
        lines.append(f"| {r['category']} | {r['n_test']} | "+" | ".join(f"{pct(x[k])} / {pct(y[k])}" for k in ("image_auroc","pixel_auroc","pixel_ap","f1"))+" |")
    lines += ["","[Raw metrics, dataset hashes and runtime versions](assets/mvtec_full/metrics.json) · [CSV](assets/mvtec_full/per_category.csv)",
        "", "### Defect localization on real images", "",
        "One fixed test example per category: first anomalous image in sorted path order, selected independently of model performance. Left to right: original input, reference mask, classical overlay, ResNet-18 overlay. Heat intensity is scaled by each model's 99th percentile of normal calibration pixels (0–2×); this is not a segmentation threshold. PASS/REVIEW uses the separately calibrated image threshold.",
        "", '<img src="assets/mvtec_full/gallery_1.jpg" width="100%" alt="Bottle, cable, capsule, carpet and grid comparison">',
        "", "<details><summary>Show remaining 10 categories</summary>", "",
        '<img src="assets/mvtec_full/gallery_2.jpg" width="100%" alt="Hazelnut, leather, metal nut, pill and screw comparison">',
        "", '<img src="assets/mvtec_full/gallery_3.jpg" width="100%" alt="Tile, toothbrush, transistor, wood and zipper comparison">',
        "", "</details>", "",
        "Images and masks: **MVTec Software GmbH**, [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), Bergmann et al. (CVPR 2019). Resized, annotated and combined with computed overlays by InspectAI. Gallery images are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research/education only; no endorsement implied. [Gallery attribution](assets/mvtec_full/ATTRIBUTION.md)."]
    body="\n".join(lines)
    (output/"comparison.md").write_text(body.replace("assets/mvtec_full/", "")+"\n",encoding="utf-8")
    (output/"ATTRIBUTION.md").write_text("# Gallery attribution\n\nOriginal photographs and masks: MVTec Software GmbH, MVTec AD (Bergmann et al., CVPR 2019). Source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad . Third-party copy: "+reports[0]["source"]+". Changes: resized images and masks, added model-derived heatmaps, labels and layouts. Adapted gallery images are licensed CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/ . Non-commercial research/education only; no endorsement implied. Contact MVTec if unsure whether intended use is permitted.\n",encoding="utf-8")
    if readme:
        content=readme.read_text(encoding="utf-8")
        if content.count(START)!=1 or content.count(END)!=1: raise ValueError("Expected marker pair")
        before,rest=content.split(START); _,after=rest.split(END)
        overview = "\n".join(lines[:10])
        link = "[All 15 categories, real-image galleries and reproduction details](assets/mvtec_full/comparison.md)"
        readme.write_text(before+START+"\n\n"+overview+"\n\n"+link+"\n\n"+END+after,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True); p.add_argument("--output",type=Path,default=Path("assets/mvtec_full"))
    p.add_argument("--update-readme",action="store_true"); a=p.parse_args()
    aggregate(a.input,a.output,Path("README.md") if a.update_readme else None)
if __name__=="__main__": main()
