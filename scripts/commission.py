"""Commission product artifacts from real normal MVTec images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from inspectai.data import read_image
from inspectai.station import quality, save_artifact, METHODS
from scripts.ablation import split_paths
from scripts.architecture_benchmark import heat_at_256
from scripts.architecture_benchmark import build
from scripts.benchmark_mvtec import COUNTS
from scripts.compare_mvtec import fingerprint


def commission(root,registry,product,method,seed=42,gate=False):
    if method not in METHODS:
        raise ValueError("Unsupported station method")
    import torch
    torch.set_num_threads(2);torch.manual_seed(seed)
    fit,cal,_,_=split_paths(root,product,seed)
    with threadpool_limits(limits=2):
        model,_=build(method,fit,seed)
        scores=[];maps=[];qualities=[]
        for p in cal:
            im=read_image(p)
            score,heat=model.predict(im)
            scores.append(score);maps.append(heat_at_256(heat).ravel());qualities.append(quality(im))
    threshold=float(np.quantile(scores,.95))
    scale=max(float(np.quantile(np.concatenate(maps),.99)),1e-12)
    fingerprint_value=fingerprint(root,product)
    version=hashlib.sha256(json.dumps(dict(dataset=fingerprint_value,method=method,seed=seed,
                                            config=vars(model.config)),sort_keys=True).encode()).hexdigest()[:16]
    artifact=registry.parent/"models"/f"{product}-{version}.npz"
    save_artifact(artifact,model,method,threshold,scale)
    limits={}
    if gate:
        # Exploratory quality limits, fitted on clean normal calibration only.
        limits=dict(min_side=192,
                    brightness_min=max(0.,float(np.quantile([q["brightness"] for q in qualities],.01))-.05),
                    brightness_max=min(1.,float(np.quantile([q["brightness"] for q in qualities],.99))+.05),
                    sharpness_min=float(np.quantile([q["sharpness"] for q in qualities],.01))*.5,
                    clipped_max=min(1.,float(np.quantile([q["clipped_fraction"] for q in qualities],.99))+.05))
    data=json.loads(registry.read_text()) if registry.exists() else {"schema_version":1,"products":[]}
    entry=dict(product=product,method=method,version=version,
               artifact=artifact.relative_to(registry.parent).as_posix(),
               sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
               dataset_sha256=fingerprint_value,n_fit=len(fit),n_calibration=len(cal),
               validation="exploratory MVTec; not production-approved",
               calibration="source normal Q95",quality_limits=limits)
    data["products"]=[e for e in data["products"] if e["product"]!=product]+[entry]
    registry.parent.mkdir(parents=True,exist_ok=True)
    tmp=registry.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(registry)
    print(product,method,artifact,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--registry",type=Path,default=Path("runs/station/registry.json"))
    p.add_argument("--product",choices=tuple(COUNTS),required=True)
    p.add_argument("--method",choices=sorted(METHODS),default="patchcore")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--quality-gate",action="store_true",help="Enable experimental normal-calibrated image quality limits")
    a=p.parse_args();commission(a.root,a.registry,a.product,a.method,a.seed,a.quality_gate)


if __name__=="__main__":main()
