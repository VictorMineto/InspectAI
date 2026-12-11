"""Full MVTec architecture, latency and acquisition robustness comparison."""
import argparse
import json
import platform
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from inspectai.data import read_image
from inspectai.patchcore import PatchCore, PatchCoreConfig
from inspectai.robustness import CONDITIONS, perturb
from scripts.ablation import split_paths, read_mask, write_csv
from scripts.architecture_benchmark import build, summarize, heat_at_256
from scripts.benchmark_mvtec import COUNTS, SOURCE
from scripts.compare_mvtec import fingerprint
from scripts.fusion import WEIGHTS, normalized_score, calibration_threshold

METHODS = ("resnet18","multiscale_texture","patchcore","patchcore_compact","patchcore_light")


def make_model(method, fit, seed):
    if method not in ("patchcore_compact","patchcore_light"):
        return build(method,fit,seed)
    config = PatchCoreConfig(size=192,bank_size=1024,candidate_size=16384,
                             embedding_dim=512 if method=="patchcore_compact" else 384,
                             backbone="wide_resnet50_2" if method=="patchcore_compact" else "resnet18",
                             seed=seed)
    model = PatchCore(config).fit((read_image(p) for p in fit),count=len(fit))
    return model,asdict(config)


def score_image(model, image):
    start=perf_counter()
    score,heat=model.predict(image)
    elapsed=(perf_counter()-start)*1000
    if not np.isfinite(score) or not np.isfinite(heat).all():
        raise ValueError("Nonfinite prediction")
    return float(score),heat,elapsed


def key(path):
    return f"{path.parent.name}/{path.stem}"


def row(method,path,score,threshold,latency,split,condition="clean"):
    return dict(method=method,image=key(path),kind=path.parent.name,split=split,
                condition=condition,score=score,threshold=threshold,
                review=score>threshold,latency_ms=latency)


def fused_rows(texture, patchcore, weight, method, threshold):
    """Pair by identity and condition. Latency is sum of separately timed branches."""
    def identity(r):
        return r["image"],r["split"],r["condition"]
    p={identity(r):r for r in patchcore}
    if len(p)!=len(patchcore) or len(texture)!=len(patchcore):
        raise ValueError("Unpaired scores")
    out=[]
    seen=set()
    for t in texture:
        ident=identity(t)
        if ident in seen or ident not in p:
            raise ValueError("Unpaired scores")
        seen.add(ident)
        r=p[ident]
        if t["kind"]!=r["kind"]:
            raise ValueError("Inconsistent label")
        if t["threshold"]<=0 or r["threshold"]<=0:
            raise ValueError("Nonpositive source threshold")
        score=float(normalized_score(t["score"]/t["threshold"],r["score"]/r["threshold"],weight))
        latency=t["latency_ms"] if weight==1 else r["latency_ms"] if weight==0 else t["latency_ms"]+r["latency_ms"]
        out.append(dict(t,method=method,score=score,threshold=threshold,
                        review=score>threshold,latency_ms=latency))
    return out


def apply_threshold(rows,threshold):
    return [dict(r,threshold=threshold,review=r["score"]>threshold) for r in rows]


def split_summary(rows,threshold):
    y={r["kind"]=="good" for r in rows}
    return summarize(rows,threshold) if len(y)==2 else None


def robust_summary(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["method"],r["condition"])].append(r)
    result=[]
    for (method,condition),rr in sorted(groups.items()):
        m=summarize(rr,rr[0]["threshold"])
        result.append(dict(method=method,condition=condition,n_images=len(rr),**m))
    return result


def run(root,category,out,seed=42):
    import torch, torchvision, sklearn
    torch.set_num_threads(2);torch.manual_seed(seed)
    fit,cal,dev,hold=split_paths(root,category,seed)
    test=sorted(dev+hold); hold_set=set(hold)
    out.mkdir(parents=True,exist_ok=True)
    split={k:[p.relative_to(root/category).as_posix() for p in v]
           for k,v in (("fit",fit),("calibration",cal),("development",dev),("holdout",hold))}
    (out/"splits.json").write_text(json.dumps(split,indent=2)+"\n")
    clean,calibration,stress,models=[],[],[],[]
    gallery={}
    example=next(p for p in test if p.parent.name!="good")
    example_im=read_image(example)
    gallery["image"]=np.asarray(example_im.resize((256,256)))
    gallery["mask"]=np.asarray(read_mask(example,example_im.size).resize((256,256),Image.Resampling.NEAREST))>0
    with threadpool_limits(limits=2):
        for method in METHODS:
            start=perf_counter()
            model,config=make_model(method,fit,seed)
            fit_seconds=perf_counter()-start
            model.predict(read_image(cal[0]))  # warmup, not included in timing
            cal_temp=[]; scales=[]
            for p in cal:
                s,h,ms=score_image(model,read_image(p))
                cal_temp.append((p,s,ms))
                scales.append(heat_at_256(h).ravel())
            threshold=float(np.quantile([s for _,s,_ in cal_temp],.95))
            scale=max(float(np.quantile(np.concatenate(scales),.99)),1e-12)
            del scales
            calibration.extend(row(method,p,s,threshold,ms,"calibration") for p,s,ms in cal_temp)
            current=[]; pixel_y=[]; pixel_s=[]
            for p in test:
                im=read_image(p)
                s,h,ms=score_image(model,im)
                mask=read_mask(p,im.size)
                pixel_y.append((np.asarray(mask.resize((256,256),Image.Resampling.NEAREST))>0).ravel())
                heat=heat_at_256(h)
                pixel_s.append(heat.ravel())
                part="holdout" if p in hold_set else "development"
                record=row(method,p,s,threshold,ms,part)
                current.append(record)
                if p==example:
                    gallery[method]=heat/scale
                if p in hold_set:
                    stress.append(record)
                    for condition in CONDITIONS[1:]:
                        modified=perturb(im,condition,key(p),seed)
                        q,_,elapsed=score_image(model,modified)
                        stress.append(row(method,p,q,threshold,elapsed,part,condition))
            y,s=np.concatenate(pixel_y),np.concatenate(pixel_s)
            report=summarize(current,threshold)
            report.update(method=method,config=config,threshold=threshold,fit_seconds=fit_seconds,
                          bank_bytes=int(model.bank.nbytes),
                          pixel_auroc_256=float(roc_auc_score(y,s)),
                          pixel_ap_256=float(average_precision_score(y,s)),
                          development=split_summary([r for r in current if r["split"]=="development"],threshold),
                          holdout=split_summary([r for r in current if r["split"]=="holdout"],threshold))
            models.append(report);clean.extend(current)
            print(category,method,json.dumps(report,allow_nan=False),flush=True)
            del model,pixel_y,pixel_s,y,s
    # Fixed clean-source fusion weights. No labels from test are used for their thresholds.
    base_clean={m:[r for r in clean if r["method"]==m] for m in METHODS}
    base_cal={m:[r for r in calibration if r["method"]==m] for m in METHODS}
    base_stress={m:[r for r in stress if r["method"]==m] for m in METHODS}
    candidates=[]; target_stress={}
    target_normals=sum(r["split"]=="development" and r["kind"]=="good"
                       for r in base_clean["patchcore"])
    for name,weight in WEIGHTS.items():
        name="source_"+name
        cc=fused_rows(base_cal["multiscale_texture"],base_cal["patchcore"],weight,name,0.)
        threshold=float(np.quantile([r["score"] for r in cc],.95))
        rr=fused_rows(base_clean["multiscale_texture"],base_clean["patchcore"],weight,name,threshold)
        # single branches are also retained for direct protocol comparison
        result=summarize(rr,threshold)
        models.append(dict(result,method=name,threshold=threshold,config={"texture_weight":weight},
                           bank_bytes=None,pixel_auroc_256=None,pixel_ap_256=None,
                           fit_seconds=None,latency_note="sum of separately timed branches for mixtures",
                           development=split_summary([r for r in rr if r["split"]=="development"],threshold),
                           holdout=split_summary([r for r in rr if r["split"]=="holdout"],threshold)))
        clean.extend(rr)
        sr=fused_rows(base_stress["multiscale_texture"],base_stress["patchcore"],weight,name,threshold)
        stress.extend(sr)
        if target_normals>=9:
            target_name=name.replace("source_","target_",1)
            normal=[r["score"] for r in rr if r["split"]=="development" and r["kind"]=="good"]
            t,k=calibration_threshold(normal,.1)
            tr=apply_threshold([dict(r,method=target_name) for r in rr],t)
            devm=split_summary([r for r in tr if r["split"]=="development"],t)
            hm=split_summary([r for r in tr if r["split"]=="holdout"],t)
            candidates.append(dict(method=target_name,texture_weight=weight,threshold=t,
                                   n_target_normals=target_normals,order_statistic=k,
                                   development=devm,holdout=hm))
            clean.extend(tr)
            target_stress[target_name]=apply_threshold([dict(r,method=target_name) for r in sr],t)
    chosen=None
    eligible=[c for c in candidates if c["development"] is not None]
    if eligible:
        chosen=max(eligible,key=lambda c:(c["development"]["recall"],c["development"]["image_auroc"],
                                          c["texture_weight"] in (0.,1.)))
        stress.extend(target_stress[chosen["method"]])
    # Choose compact variant only on previously examined clean development; report all full-test results.
    ref=next(m for m in models if m["method"]=="patchcore")
    fast=[m for m in models if m["method"] in ("patchcore","patchcore_compact","patchcore_light")
          and m["development"] is not None and ref["development"] is not None
          and m["development"]["image_auroc"]>=ref["development"]["image_auroc"]-.02
          and m["development"]["recall"]>=ref["development"]["recall"]-.05
          and m["development"]["fpr"]<=ref["development"]["fpr"]+.05]
    selected_fast=min(fast,key=lambda m:m["development"]["median_ms"])["method"] if fast else None
    robust=robust_summary(stress)
    write_csv(out/"predictions.csv",clean)
    write_csv(out/"calibration.csv",calibration)
    write_csv(out/"stress_predictions.csv",stress)
    write_csv(out/"robustness.csv",robust)
    report=dict(category=category,dataset="MVTec AD",source=SOURCE,seed=seed,
                dataset_sha256=fingerprint(root,category),
                n_fit=len(fit),n_calibration=len(cal),n_test=len(test),n_holdout=len(hold),
                threads=2,python=platform.python_version(),platform=platform.platform(),
                versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,
                              sklearn=sklearn.__version__,numpy=np.__version__),
                models=models,selected_fast=selected_fast,target_candidates=candidates,
                selected_target=chosen,target_normals=target_normals,
                target_status="available" if candidates else "insufficient target normal images",
                conditions=list(CONDITIONS),
                status="exploratory; official test and retrospective subsets previously examined")
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    figures(out,category,models,robust,gallery,chosen)


def figures(out,category,models,robust,gallery,chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    fig,ax=plt.subplots(figsize=(6,4))
    for m in models:
        if m["method"] not in METHODS: continue
        ax.scatter(m["median_ms"],m["image_auroc"],s=35,label=m["method"])
    ax.set(xlabel="Median CPU prediction (ms)",ylabel="Image AUROC",title=f"{category}: accuracy / latency")
    ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/"latency.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    names=list(METHODS)+([chosen["method"]] if chosen else [])
    for name in names:
        rr={r["condition"]:r for r in robust if r["method"]==name}
        for ax,metric in zip(axes,("recall","fpr")):
            ax.plot(range(len(CONDITIONS)),[rr[c][metric] for c in CONDITIONS],marker="o",ms=3,label=name)
            ax.set(ylabel=metric,ylim=(0,1.02))
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    axes[-1].set_xticks(range(len(CONDITIONS)),CONDITIONS,rotation=35,ha="right")
    fig.suptitle(f"{category}: fixed clean thresholds under acquisition stress")
    fig.tight_layout();fig.savefig(out/"robustness.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2+len(METHODS),figsize=(12,2.4))
    for ax,k in zip(axes,("image","mask",*METHODS)):
        if k=="image": ax.imshow(gallery[k])
        elif k=="mask": ax.imshow(gallery[k],cmap="gray",vmin=0,vmax=1)
        else:
            ax.imshow(gallery["image"])
            ax.imshow(gallery[k],cmap="inferno",vmin=0,vmax=2,alpha=.6)
        ax.set_title(k.replace("_"," "),fontsize=8);ax.axis("off")
    fig.tight_layout();fig.savefig(out/"maps.jpg",dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--category",choices=tuple(COUNTS),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    run(a.root,a.category,a.output,a.seed)


if __name__=="__main__":
    main()
