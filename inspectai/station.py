"""Local multi-product inspection station; versioned, explicitly configured models."""
import base64
import csv
import hashlib
import io
import json
import re
import sqlite3
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import laplace
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from sklearn.neighbors import NearestNeighbors

from .model import Detector, Config
from .patchcore import PatchCore, PatchCoreConfig
from .texture import multiscale_texture
from .evaluate import colorize

METHODS = {"resnet18", "multiscale_texture", "patchcore"}
MAX_BYTES = 8*1024*1024
MAX_PIXELS = 4_000_000


def utc():
    return datetime.now(timezone.utc).isoformat()


def quality(image):
    """Fixed measurement grid; brightness and sharpness are product dependent."""
    gray = np.asarray(image.convert("L").resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/255
    return dict(width=image.width,height=image.height,brightness=float(gray.mean()),
                sharpness=float(np.var(laplace(gray))),
                clipped_fraction=float(np.mean((gray<=.01)|(gray>=.99))))


def quality_reasons(measured, limits):
    reasons=[]
    if min(measured["width"],measured["height"])<limits.get("min_side",0):
        reasons.append("resolution")
    for field,lo,hi in (("brightness","brightness_min","brightness_max"),
                        ("sharpness","sharpness_min",None),
                        ("clipped_fraction",None,"clipped_max")):
        if (lo and lo in limits and measured[field]<limits[lo]) or (hi and hi in limits and measured[field]>limits[hi]):
            reasons.append(field)
    return reasons


def save_artifact(path, model, method, threshold, map_scale):
    """Numeric NPZ only. The pretrained network is reconstructed from fixed weights."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    metadata=dict(method=method,config=vars(model.config),threshold=float(threshold),map_scale=float(map_scale))
    arrays={"bank":model.bank,"metadata":json.dumps(metadata)}
    if isinstance(model,Detector):
        arrays.update(mean=model.mean,scale=model.scale)
    with path.open("wb") as file:
        np.savez_compressed(file,**arrays)


def load_artifact(path, expected_method):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data["metadata"]))
        method=meta["method"]
        if method!=expected_method or method not in METHODS:
            raise ValueError("Artifact method mismatch")
        bank=np.asarray(data["bank"],dtype=np.float32)
        threshold,scale=float(meta["threshold"]),float(meta["map_scale"])
        if bank.ndim!=2 or not bank.size or not np.isfinite(bank).all() or not np.isfinite([threshold,scale]).all() or threshold<0 or scale<=0:
            raise ValueError("Invalid artifact")
        if method.startswith("patchcore"):
            config=PatchCoreConfig(**meta["config"])
            if bank.shape[1]!=config.embedding_dim or not config.neighbours<=len(bank)<=config.bank_size:
                raise ValueError("Invalid PatchCore bank")
            model=PatchCore(config);model.bank=bank
            model.index=NearestNeighbors(algorithm="brute",metric="euclidean",n_jobs=1).fit(bank)
        else:
            config=Config(**meta["config"])
            if config.backend!=("resnet18" if method=="resnet18" else "texture"):
                raise ValueError("Invalid detector backend")
            model=Detector(config)
            if method=="multiscale_texture":
                model.extract=multiscale_texture
            model.bank=bank
            model.mean=np.asarray(data["mean"],dtype=np.float32)
            model.scale=np.asarray(data["scale"],dtype=np.float32)
            expected=384 if method=="resnet18" else 18
            if (bank.shape[1]!=expected or len(bank)>config.bank_size or model.mean.shape!=(expected,)
                or model.scale.shape!=(expected,) or not np.isfinite(model.mean).all()
                or not np.isfinite(model.scale).all() or np.any(model.scale<=0)):
                raise ValueError("Invalid normalized bank")
            model._index()
        return model,threshold,scale


class Registry:
    def __init__(self,path):
        self.path=Path(path)
        self.root=self.path.parent.resolve()
        self.entries={}
        if not self.path.exists():
            return
        data=json.loads(self.path.read_text())
        if data.get("schema_version")!=1:
            raise ValueError("Unsupported registry schema")
        for entry in data["products"]:
            name=entry["product"]
            if not re.fullmatch(r"[a-z0-9_-]{1,64}",name) or name in self.entries:
                raise ValueError("Invalid or duplicate product")
            if entry["method"] in ("patchcore_compact", "patchcore_light"):
                # Archived configurations are no longer available for new inspections.
                continue
            if entry["method"] not in METHODS or not entry["version"]:
                raise ValueError("Invalid model configuration")
            target=(self.root/entry["artifact"]).resolve()
            if not target.is_relative_to(self.root):
                raise ValueError("Artifact outside registry directory")
            self.entries[name]=dict(entry,artifact_path=target)
        self.load=lru_cache(maxsize=3)(self._load)

    def _load(self,product):
        entry=self.entries[product]
        if hashlib.sha256(entry["artifact_path"].read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError("Model artifact checksum mismatch")
        return load_artifact(entry["artifact_path"],entry["method"])

    def public(self):
        return [dict(product=k,method=v["method"],version=v["version"],
                     available=v["artifact_path"].is_file(),quality_gate=bool(v.get("quality_limits")),
                     validation=v.get("validation","exploratory")) for k,v in sorted(self.entries.items())]


class History:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS inspections(
              id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, product TEXT NOT NULL,
              model_version TEXT NOT NULL, method TEXT NOT NULL, filename TEXT NOT NULL,
              image_sha256 TEXT NOT NULL, decision TEXT NOT NULL, score REAL, threshold REAL,
              inference_ms REAL, processing_ms REAL NOT NULL, quality_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS reviews(
              id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspections(id),
              created_at TEXT NOT NULL, verdict TEXT NOT NULL, operator TEXT NOT NULL, note TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS inspections_product_id ON inspections(product,id);
            CREATE INDEX IF NOT EXISTS reviews_inspection_id ON reviews(inspection_id,id);
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path,timeout=10)) as db:
            db.row_factory=sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def add(self,r):
        keys=("created_at","product","model_version","method","filename","image_sha256",
              "decision","score","threshold","inference_ms","processing_ms","quality_json")
        with self.connect() as db:
            return db.execute("INSERT INTO inspections("+",".join(keys)+") VALUES ("+
                              ",".join("?" for _ in keys)+")",[r[k] for k in keys]).lastrowid

    def list(self,product=None,limit=100,after=0):
        query="""SELECT i.*, (SELECT verdict FROM reviews r WHERE r.inspection_id=i.id ORDER BY r.id DESC LIMIT 1) AS operator_verdict
                 FROM inspections i WHERE i.id>?"""
        args=[after]
        if product:
            query+=" AND i.product=?";args.append(product)
        query+=" ORDER BY i.id DESC LIMIT ?";args.append(limit)
        with self.connect() as db:
            return [dict(r) for r in db.execute(query,args)]

    def review(self,inspection_id,verdict,operator,note):
        with self.connect() as db:
            if not db.execute("SELECT id FROM inspections WHERE id=?",(inspection_id,)).fetchone():
                raise KeyError(inspection_id)
            return db.execute("INSERT INTO reviews(inspection_id,created_at,verdict,operator,note) VALUES(?,?,?,?,?)",
                              (inspection_id,utc(),verdict,operator,note)).lastrowid

    def reviews(self,inspection_id):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM reviews WHERE inspection_id=? ORDER BY id",(inspection_id,))]

    def stats(self,product=None):
        with self.connect() as db:
            rows=db.execute("SELECT decision,COUNT(*) n,AVG(inference_ms) avg_ms FROM inspections"+
                            (" WHERE product=?" if product else "")+" GROUP BY decision",
                            (product,) if product else ()).fetchall()
            return [dict(r) for r in rows]


class Review(BaseModel):
    verdict: Literal["CONFORMING","DEFECTIVE","REACQUIRE"]
    operator: str=Field(min_length=1,max_length=80)
    note: str=Field(default="",max_length=1000)


def decode(file):
    data=file.file.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:
        raise HTTPException(413,"Image exceeds 8 MiB")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ("JPEG","PNG","WEBP"):
                raise HTTPException(415,"Use JPEG, PNG or WebP")
            if original.width*original.height>MAX_PIXELS:
                raise HTTPException(413,"Image exceeds 4 megapixels")
            image=original.convert("RGB")
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(400,"Invalid image")
    return image,hashlib.sha256(data).hexdigest()


def png(array):
    b=io.BytesIO();Image.fromarray(array).save(b,format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


def safe_csv(value):
    # Prevent spreadsheet formula interpretation of user-controlled fields.
    return "'"+value if isinstance(value,str) and value.startswith(("=","+","-","@","\t","\r")) else value


def station_router(registry_path,history_path):
    router=APIRouter()
    registry=Registry(registry_path)
    history=History(history_path)
    lock=RLock()  # one inference at a time; limit CPU and model cache contention

    @router.get("/station",response_class=HTMLResponse)
    def station():
        return Path(__file__).with_name("station.html").read_text(encoding="utf-8")

    @router.get("/station/products")
    def products():
        return registry.public()

    @router.post("/station/inspect")
    def inspect(product:str=Form(...),file:UploadFile=File(...)):
        start=perf_counter()
        if product not in registry.entries:
            raise HTTPException(404,"Unknown product")
        entry=registry.entries[product]
        image,digest=decode(file)
        measured=quality(image)
        reasons=quality_reasons(measured,entry.get("quality_limits",{}))
        result=dict(created_at=utc(),product=product,model_version=entry["version"],
                    method=entry["method"],filename=Path(file.filename or "image").name[:255],
                    image_sha256=digest,decision="REACQUIRE",score=None,threshold=None,inference_ms=None,
                    quality=measured,quality_reasons=reasons)
        if not reasons:
            with lock:
                try:
                    model,threshold,scale=registry.load(product)
                    t=perf_counter();score,heat=model.predict(image);ms=(perf_counter()-t)*1000
                    if not np.isfinite(score) or not np.isfinite(heat).all():
                        raise ValueError("Nonfinite prediction")
                except (OSError,ValueError,RuntimeError,KeyError) as exc:
                    raise HTTPException(503,"Model unavailable or invalid; commission product first") from exc
            color=colorize(heat,scale)
            overlay=np.uint8(.55*np.asarray(image)+.45*color)
            result.update(decision="REVIEW" if score>threshold else "PASS",score=float(score),
                          threshold=threshold,inference_ms=ms,heatmap_png=png(color),overlay_png=png(overlay))
        result["processing_ms"]=(perf_counter()-start)*1000
        result["id"]=history.add(dict(result,quality_json=json.dumps(dict(measured,reasons=reasons))))
        return result

    @router.get("/station/history")
    def inspections(product:str|None=None,limit:int=100):
        return history.list(product,min(max(limit,1),500))

    @router.get("/station/stats")
    def stats(product:str|None=None):
        return history.stats(product)

    @router.post("/station/history/{inspection_id}/review")
    def review(inspection_id:int,body:Review):
        try:
            return {"review_id":history.review(inspection_id,body.verdict,body.operator,body.note)}
        except KeyError:
            raise HTTPException(404,"Inspection not found")

    @router.get("/station/history/{inspection_id}/reviews")
    def reviews(inspection_id:int):
        return history.reviews(inspection_id)

    @router.get("/station/export")
    def export(product:str|None=None):
        rows=history.list(product,10000)
        file=io.StringIO()
        if rows:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows({k:safe_csv(v) for k,v in r.items()} for r in rows)
        else:
            file.write("id,product,decision\n")
        return Response(file.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=inspections.csv"})

    return router
