"""Evaluation and visualization on untouched test data."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix
from .data import synthetic_splits, mvtec_splits
from .model import Detector, Config


def colorize(heat, scale):
    from matplotlib import colormaps
    return np.uint8(colormaps['inferno'](np.clip(heat/max(scale,1e-9),0,1))[...,:3]*255)


def evaluate(model, test, *, records=None):
    labels=[]; scores=[]; times=[]; masks=[]; pixels=[]; examples=[]
    for name,kind,im,mask in test:
        start=perf_counter(); score,heat=model.predict(im); times.append((perf_counter()-start)*1000)
        if records is not None:
            records.append(dict(image=name, defect_type=kind, score=float(score),
                                threshold=float(model.threshold), review=bool(score > model.threshold)))
        labels.append(int(kind!='good')); scores.append(score)
        shape=(model.config.size,model.config.size)
        masks.append(np.asarray(mask.resize(shape,Image.Resampling.NEAREST)).ravel()>0)
        pixels.append(np.asarray(Image.fromarray(heat.astype(np.float32)).resize(shape,Image.Resampling.BILINEAR)).ravel())
        if not any(e[0]==kind for e in examples): examples.append((kind,im,mask,score,heat))
    pred=np.asarray(scores)>model.threshold
    p,r,f,_=precision_recall_fscore_support(labels,pred,average='binary',zero_division=0)
    y=np.concatenate(masks); s=np.concatenate(pixels)
    metrics=dict(n_test=len(labels),n_good=int(sum(np.asarray(labels)==0)),n_defective=int(sum(labels)),threshold=model.threshold,
                 image_auroc=float(roc_auc_score(labels,scores)),image_ap=float(average_precision_score(labels,scores)),
                 pixel_auroc=float(roc_auc_score(y,s)),pixel_ap=float(average_precision_score(y,s)),
                 precision=float(p),recall=float(r),f1=float(f),confusion=confusion_matrix(labels,pred,labels=[0,1]).tolist(),median_inference_ms=float(np.median(times)))
    return metrics,examples


def montage(examples, threshold, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(examples),4,figsize=(8,2.1*len(examples)),squeeze=False,facecolor='#101b2a')
    for i,(kind,im,mask,score,heat) in enumerate(examples):
        rgb=np.asarray(im.convert('RGB')); color=colorize(heat,threshold)
        overlay=np.uint8(.55*rgb+.45*color)
        for j,data in enumerate((rgb,np.asarray(mask),color,overlay)):
            ax=axes[i,j]; ax.imshow(data,cmap='gray',vmin=0,vmax=255); ax.axis('off')
            if i==0: ax.set_title(('Input','Reference mask','Anomaly map','Overlay')[j],color='white',fontsize=11)
        axes[i,0].text(.02,.02,f'{kind.upper()} | {score:.2f}',transform=axes[i,0].transAxes,color='white',fontsize=8,bbox=dict(facecolor='#101b2a',alpha=.9,edgecolor='none'))
    fig.suptitle('InspectAI | held-out inspection examples',color='white',fontsize=14,fontweight='bold')
    fig.tight_layout(rect=(0,0,1,.96),pad=.6); fig.savefig(path,dpi=130,facecolor=fig.get_facecolor()); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['synthetic','mvtec'],default='synthetic'); p.add_argument('--root',type=Path); p.add_argument('--category')
    p.add_argument('--backend',choices=['texture','resnet18'],default='texture'); p.add_argument('--size',type=int,default=192); p.add_argument('--bank-size',type=int,default=1024)
    p.add_argument('--output',type=Path,default=Path('runs/demo')); args=p.parse_args()
    if args.dataset=='mvtec' and (not args.root or not args.category): p.error('--root and --category are required for MVTec AD')
    train,cal,test=synthetic_splits() if args.dataset=='synthetic' else mvtec_splits(args.root,args.category)
    model=Detector(Config(backend=args.backend,size=args.size,bank_size=args.bank_size)).fit(train); model.calibrate(cal)
    metrics,examples=evaluate(model,test); metrics.update(dataset=args.dataset,category=args.category,backend=args.backend,n_train=len(train),n_calibration=len(cal),config=vars(model.config))
    args.output.mkdir(parents=True,exist_ok=True); model.save(args.output/'model.npz')
    (args.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n'); montage(examples,model.threshold,args.output/'examples.png')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()
