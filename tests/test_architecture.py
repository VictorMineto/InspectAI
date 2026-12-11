import numpy as np
import pytest
from PIL import Image
from inspectai.patchcore import PatchCore, PatchCoreConfig, projected_coreset, reweighted_score
from inspectai.texture import multiscale_texture
from scripts.architecture_benchmark import summarize


def test_coreset_reproducibility():
    x=np.random.default_rng(42).normal(size=(30,8)).astype(np.float32)
    a=projected_coreset(x,10,4,42)
    b=projected_coreset(x,10,4,42)
    assert np.array_equal(a,b) and len(np.unique(a))==10


def test_reweighting():
    assert reweighted_score(2.,[1.,1.])==pytest.approx(1.)
    assert np.isfinite(reweighted_score(1000.,[1000.,1001.]))
    assert 0<=reweighted_score(5.,[5.,6.,7.])<=5


def test_patchcore_without_weights():
    def extract(im):
        return np.asarray(im.resize((4,4)),dtype=np.float32)/255
    rng=np.random.default_rng(42)
    images=[Image.fromarray(rng.integers(0,20,(16,16,3),dtype=np.uint8)) for _ in range(4)]
    config=PatchCoreConfig(size=64,bank_size=16,candidate_size=32,projection_dim=4,neighbours=3)
    model=PatchCore(config,extractor=extract).fit(iter(images),count=4)
    normal,heat=model.predict(images[0])
    anomaly,_=model.predict(Image.new("RGB",(16,16),"white"))
    assert heat.shape==(16,16) and np.isfinite(heat).all()
    assert anomaly>normal>=0


def test_texture_shape():
    x=multiscale_texture(Image.new("RGB",(64,64),"gray"),64)
    assert x.shape==(16,16,18) and np.isfinite(x).all()


def test_fixed_threshold_and_oracle_are_distinct():
    rows=[dict(kind=k,score=s,latency_ms=1.) for k,s in
          [("good",.1),("good",.2),("scratch",.8),("scratch",.9)]]
    m=summarize(rows,.85)
    assert m["recall"]==.5 and m["fpr"]==0 and m["oracle_recall_at_10pct_fpr"]==1
