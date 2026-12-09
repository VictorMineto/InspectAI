"""Synthetic aligned PCB-like parts and MVTec AD category loader."""
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np


def synthetic(seed, defect='good', size=192):
    rng = np.random.default_rng(seed)
    im = Image.new('RGB', (192, 192), (22, 38, 42))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((13, 13, 178, 178), radius=10, fill=(35, 91, 77), outline=(89, 134, 111), width=2)
    for y in range(31, 170, 23):
        d.line([(23, y), (65, y), (81, y+7), (150, y+7), (169, y)], fill=(110, 142, 89), width=2)
    for x in (29, 162):
        for y in (28, 73, 118, 163):
            d.ellipse((x-5,y-5,x+5,y+5), fill=(191, 157, 83), outline=(235, 205, 132), width=1)
            d.ellipse((x-2,y-2,x+2,y+2), fill=(26, 40, 43))
    for x,y in [(51,48),(113,43),(48,113),(113,119)]:
        for i in range(4):
            d.rectangle((x-6,y+4+i*6,x+35,y+7+i*6), fill=(166,172,156))
        d.rounded_rectangle((x,y,x+29,y+27),radius=3,fill=(32,39,47),outline=(96,109,108))
        d.line((x+5,y+5,x+19,y+5),fill=(107,116,112),width=1)
    mask = Image.new('L', im.size); md = ImageDraw.Draw(mask)
    x,y = int(rng.integers(65,105)), int(rng.integers(75,101))
    if defect == 'scratch':
        line = [(x-17,y+14),(x+18,y-13)]
        d.line(line,fill=(235,199,136),width=5); md.line(line,fill=255,width=5)
    elif defect == 'stain':
        box=(x-12,y-10,x+12,y+10)
        d.ellipse(box,fill=(114,49,47)); md.ellipse(box,fill=255)
    elif defect == 'missing':
        box=(51,48,80,75)
        d.rectangle(box,fill=(187,111,58)); md.rectangle(box,fill=255)
    elif defect != 'good':
        raise ValueError(defect)
    arr=np.asarray(im,dtype=np.float32)*rng.uniform(.97,1.03)+rng.normal(0,1.8,(192,192,3))
    return Image.fromarray(np.uint8(np.clip(arr,0,255))).resize((size,size)), mask.resize((size,size),Image.Resampling.NEAREST)


def synthetic_splits():
    train=[synthetic(i)[0] for i in range(24)]
    calibration=[synthetic(100+i)[0] for i in range(20)]
    test=[(f'{kind}_{i:02d}',kind,*synthetic(1000+j*100+i,kind)) for j,kind in enumerate(('good','scratch','stain','missing')) for i in range(12)]
    return train,calibration,test


def read_image(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def mvtec_splits(root, category, seed=42):
    base=Path(root)/category
    normal=sorted((base/'train'/'good').glob('*.png'))
    if len(normal)<5:
        raise ValueError(f'Expected at least five training PNGs in {base}/train/good')
    rng=np.random.default_rng(seed)
    rng.shuffle(normal)
    n=max(1,len(normal)//5)
    train=[read_image(p) for p in normal[n:]]
    calibration=[read_image(p) for p in normal[:n]]
    test=[]
    for p in sorted((base/'test').glob('*/*.png')):
        image=read_image(p); kind=p.parent.name
        if kind=='good': mask=Image.new('L',image.size)
        else:
            mp=base/'ground_truth'/kind/(p.stem+'_mask.png')
            with Image.open(mp) as m: mask=m.convert('L')
            if mask.size!=image.size: raise ValueError(f'Mask size mismatch: {mp}')
        test.append((f'{kind}/{p.stem}',kind,image,mask))
    if not test: raise ValueError('No test images found')
    return train,calibration,test
