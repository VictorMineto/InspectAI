"""Compare both feature extractors on identical MVTec AD splits."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from inspectai.data import mvtec_splits
from inspectai.model import Config, Detector
from inspectai.evaluate import evaluate

START = "<!-- REAL_BENCHMARK_START -->"
END = "<!-- REAL_BENCHMARK_END -->"

def fingerprint(root, category):
    base = root / category
    h = hashlib.sha256()
    for path in sorted(base.rglob("*.png")):
        h.update(path.relative_to(base).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()

def table(report):
    rows = [
        "| Feature extractor | Image AUROC | Pixel AUROC | Pixel AP | Precision | Recall | F1 | CPU median (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        label = "Classical texture" if m["backend"] == "texture" else "Frozen ResNet-18"
        rows.append(f"| {label} | {m['image_auroc']:.4f} | {m['pixel_auroc']:.4f} | {m['pixel_ap']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['median_inference_ms']:.2f} |")
    a,b = report["models"]
    rows += ["", f"ResNet-18 minus texture: **{100*(b['image_auroc']-a['image_auroc']):+.2f} pp** image AUROC; **{100*(b['pixel_ap']-a['pixel_ap']):+.2f} pp** pixel AP. CPU latency ratio: **{b['median_inference_ms']/a['median_inference_ms']:.2f}x**.",
        "", f"Both models: {report['n_train']} normal fitting images, {report['n_calibration']} separate normal calibration images, {report['n_test']} official test images ({a['n_good']} normal / {a['n_defective']} defective). Identical {report['size']}×{report['size']} inputs, patch budget {report['bank_size']}, seed {report['seed']}, normal-only 95th-percentile calibration; timings exclude I/O and overlay rendering.",
        "", "Dataset: MVTec AD, metal_nut (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0). Research benchmark only. [Full metrics and provenance](assets/mvtec/metrics.json)."]
    return "\n".join(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--category",default="metal_nut",choices=["metal_nut"])
    p.add_argument("--output",type=Path,default=Path("assets/mvtec"))
    p.add_argument("--size",type=int,default=192)
    p.add_argument("--bank-size",type=int,default=1024)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--update-readme",action="store_true")
    args=p.parse_args()
    import torch, torchvision, sklearn, scipy
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train,cal,test=mvtec_splits(args.root,args.category,args.seed)
    n_good=sum(kind=="good" for _,kind,_,_ in test)
    if (len(train)+len(cal),n_good,len(test)-n_good)!=(220,22,93):
        raise ValueError("Incomplete MVTec metal_nut category: expected 220 train / 22 good test / 93 defective test")
    if not all(np.asarray(mask).any() for _,kind,_,mask in test if kind!="good"):
        raise ValueError("Missing or empty anomaly mask")
    report=dict(dataset="MVTec AD",category=args.category,sha256=fingerprint(args.root,args.category),
        n_train=len(train),n_calibration=len(cal),n_test=len(test),size=args.size,bank_size=args.bank_size,seed=args.seed,
        python=platform.python_version(),platform=platform.platform(),cpu=platform.processor(),threads=2,
        versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__),models=[])
    with threadpool_limits(limits=2):
        for backend in ("texture","resnet18"):
            config=Config(backend=backend,size=args.size,bank_size=args.bank_size,seed=args.seed)
            model=Detector(config)
            start=perf_counter()
            model.fit(train); model.calibrate(cal)
            fit_seconds=perf_counter()-start
            model.predict(cal[0])  # warm up before timing
            metrics,_=evaluate(model,test)
            metrics.update(backend=backend,fit_and_calibration_seconds=fit_seconds,config=vars(config),feature_dimensions=int(model.bank.shape[1]))
            if not all(np.isfinite(metrics[k]) for k in ("image_auroc","pixel_auroc","pixel_ap","median_inference_ms")):
                raise ValueError("Non-finite metric")
            report["models"].append(metrics)
            print(json.dumps(metrics),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (args.output/"comparison.md").write_text(table(report)+"\n",encoding="utf-8")
    if args.update_readme:
        path=Path("README.md"); readme=path.read_text(encoding="utf-8")
        if readme.count(START)!=1 or readme.count(END)!=1:
            raise ValueError("Expected exactly one benchmark marker pair")
        before,rest=readme.split(START); _,after=rest.split(END)
        path.write_text(before+START+"\n\n"+table(report)+"\n\n"+END+after,encoding="utf-8")

if __name__=="__main__":
    main()
