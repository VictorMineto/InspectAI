"""Paired, category-wise MVTec AD evaluation and reproducible gallery."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from inspectai.data import mvtec_splits
from inspectai.model import Detector, Config
from inspectai.evaluate import evaluate
from scripts.compare_mvtec import fingerprint

COUNTS = {
    "bottle": (209,20,63), "cable": (224,58,92), "capsule": (219,23,109),
    "carpet": (280,28,89), "grid": (264,21,57), "hazelnut": (391,40,70),
    "leather": (245,32,92), "metal_nut": (220,22,93), "pill": (267,26,141),
    "screw": (320,41,119), "tile": (230,33,84), "toothbrush": (60,12,30),
    "transistor": (213,60,40), "wood": (247,19,60), "zipper": (240,32,119),
}
BACKENDS = ("texture","resnet18")
KEYS = ("image_auroc","image_ap","pixel_auroc","pixel_ap","precision","recall","f1","median_inference_ms")
SOURCE = "https://huggingface.co/datasets/foersben/mvtec-ad/tree/9dad567eaa222b250e87e6c25d097da4a4c5dbd2"

def resized_heat(heat, size=192):
    return np.asarray(Image.fromarray(heat.astype(np.float32)).resize((size,size),Image.Resampling.BILINEAR))

def plot_example(category, example, predictions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    name, kind, im, mask = example
    fig, axes = plt.subplots(1,4,figsize=(10,2.95),facecolor="#101b2a")
    fig.suptitle(category.replace("_"," ").upper()+"  |  "+name, color="white", fontsize=13, fontweight="bold",y=.98)
    image = np.asarray(im.convert("RGB").resize((192,192),Image.Resampling.BILINEAR))
    axes[0].imshow(image)
    axes[1].imshow(mask.resize((192,192),Image.Resampling.NEAREST),cmap="gray",vmin=0,vmax=255)
    titles=["Input","Reference mask"]
    for i,backend in enumerate(BACKENDS,2):
        score, heat, scale, threshold = predictions[backend]
        hm = resized_heat(heat)/scale
        axes[i].imshow(image)
        axes[i].imshow(hm,cmap="inferno",norm=Normalize(0,2,clip=True),alpha=.63)
        titles.append(("Texture" if backend=="texture" else "ResNet-18")+" | "+("REVIEW" if score>threshold else "PASS"))
    for ax,title in zip(axes,titles):
        ax.set_title(title,color="#f1f5f9",fontsize=10,pad=6); ax.axis("off")
    fig.subplots_adjust(left=.015,right=.985,top=.81,bottom=.15,wspace=.07)
    fig.text(.5,.04,"Overlay scale: 0–2 × normal calibration pixel Q99 (per model) | MVTec AD, CC BY-NC-SA 4.0",ha="center",color="#aabccc",fontsize=9)
    fig.savefig(path,dpi=130,facecolor=fig.get_facecolor()); plt.close(fig)

def run_category(root, category, output, size=192, bank_size=1024, seed=42, source="local"):
    import torch, torchvision, scipy, sklearn
    torch.set_num_threads(2); torch.manual_seed(seed)
    train,cal,test=mvtec_splits(root,category,seed)
    good=sum(kind=="good" for _,kind,_,_ in test)
    expected=COUNTS[category]
    if (len(train)+len(cal),good,len(test)-good)!=expected:
        raise ValueError(f"{category}: incomplete dataset; expected {expected}")
    if not all(np.asarray(mask).any() for _,kind,_,mask in test if kind!="good"):
        raise ValueError("Missing or empty anomaly mask")
    example=next(item for item in test if item[1]!="good")
    predictions={}
    decisions=[]
    report=dict(dataset="MVTec AD",category=category,source=source,sha256=fingerprint(root,category),
        n_train=len(train),n_calibration=len(cal),n_test=len(test),n_good=good,n_defective=len(test)-good,
        size=size,bank_size=bank_size,seed=seed,quantile=.95,threads=2,
        python=platform.python_version(),platform=platform.platform(),
        versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        sample=example[0],models=[])
    output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        for backend in BACKENDS:
            config=Config(backend=backend,size=size,bank_size=bank_size,seed=seed)
            model=Detector(config)
            start=perf_counter(); model.fit(train); model.calibrate(cal)
            fit_seconds=perf_counter()-start
            model.predict(cal[0])
            records = []
            metrics,_=evaluate(model,test,records=records)
            decisions.extend(dict(backend=backend, **row) for row in records)
            if not all(np.isfinite(metrics[k]) for k in KEYS): raise ValueError("Non-finite metric")
            # The scale is determined solely on normal calibration images, not the displayed defect.
            cal_pixels=np.concatenate([resized_heat(model.predict(im)[1],size).ravel() for im in cal])
            scale=max(float(np.quantile(cal_pixels,.99)),1e-9)
            score,heat=model.predict(example[2])
            predictions[backend]=(score,heat,scale,model.threshold)
            metrics.update(backend=backend,config=vars(config),feature_dimensions=int(model.bank.shape[1]),
                fit_and_calibration_seconds=fit_seconds,visualization_pixel_q99=scale,sample_score=score)
            report["models"].append(metrics)
            print(category,backend,json.dumps(metrics),flush=True)
    with (output/"predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    plot_example(category,example,predictions,output/"comparison.jpg")
    (output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--category",choices=tuple(COUNTS),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,default=192)
    p.add_argument("--bank-size",type=int,default=1024)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--source",default="local")
    a=p.parse_args()
    run_category(a.root,a.category,a.output,a.size,a.bank_size,a.seed,a.source)
if __name__=="__main__": main()
