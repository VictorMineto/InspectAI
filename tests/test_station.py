import hashlib
import io
import json
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from inspectai.api import create_app
from inspectai.model import Config, Detector
from inspectai.texture import multiscale_texture
from inspectai.station import save_artifact, load_artifact, quality, quality_reasons


def test_station_end_to_end(tmp_path):
    rng=np.random.default_rng(42)
    images=[Image.fromarray(rng.integers(10,100,(64,64,3),dtype=np.uint8)) for _ in range(5)]
    model=Detector(Config(size=64,bank_size=32))
    model.extract=multiscale_texture
    model.fit(images[:3])
    threshold=model.calibrate(images[3:])
    artifact=tmp_path/"model.npz"
    save_artifact(artifact,model,"multiscale_texture",threshold,1.)
    restored,t,_=load_artifact(artifact,"multiscale_texture")
    assert t==threshold and np.isclose(restored.predict(images[0])[0],model.predict(images[0])[0])
    registry=tmp_path/"registry.json"
    entry=dict(product="screw",version="v1",method="multiscale_texture",artifact="model.npz",
               sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),quality_limits={"min_side":32})
    registry.write_text(json.dumps({"schema_version":1,"products":[entry]}))
    client=TestClient(create_app(tmp_path/"legacy.npz",registry_path=registry,history_path=tmp_path/"db.sqlite3"))
    assert client.get("/station").status_code==200
    assert client.get("/station/products").json()[0]["product"]=="screw"
    def send(im,product="screw"):
        b=io.BytesIO();im.save(b,format="PNG")
        return client.post("/station/inspect",data={"product":product},files={"file":("part.png",b.getvalue(),"image/png")})
    r=send(images[0]);assert r.status_code==200
    result=r.json();assert result["decision"] in ("PASS","REVIEW") and result["overlay_png"]
    rid=result["id"]
    assert send(Image.new("RGB",(16,16))).json()["decision"]=="REACQUIRE"
    assert send(images[0],"unknown").status_code==404
    assert client.post(f"/station/history/{rid}/review",json={"verdict":"CONFORMING","operator":"test"}).status_code==200
    assert client.post(f"/station/history/{rid}/review",json={"verdict":"DEFECTIVE","operator":"test"}).status_code==200
    assert len(client.get(f"/station/history/{rid}/reviews").json())==2
    assert client.get("/station/history").json()[1]["operator_verdict"]=="DEFECTIVE"
    assert "screw" in client.get("/station/export").text
    assert sum(r["n"] for r in client.get("/station/stats").json())==2


def test_quality_limits():
    q=quality(Image.new("RGB",(64,64),"black"))
    assert set(quality_reasons(q,{"brightness_min":.1,"sharpness_min":.001,"min_side":100}))=={"brightness","sharpness","resolution"}
    assert quality_reasons(q,{})==[]
