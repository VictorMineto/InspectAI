import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from inspectai.data import synthetic, synthetic_splits, mvtec_splits
from inspectai.model import Config, Detector, coreset
from inspectai.api import create_app
from inspectai.evaluate import evaluate


@pytest.fixture(scope='module')
def fitted():
    train,cal,test=synthetic_splits()
    model=Detector(Config()).fit(train); model.calibrate(cal)
    return model,test


def test_coreset_reproducible():
    x=np.arange(100,dtype=float).reshape(50,2)
    a=coreset(x,10,42); b=coreset(x,10,42)
    assert np.array_equal(a,b) and len(np.unique(a,axis=0))==10


def test_split_and_masks():
    train,cal,test=synthetic_splits()
    assert (len(train),len(cal),len(test))==(24,20,48)
    assert all((np.asarray(mask).max()>0)==(kind!='good') for _,kind,_,mask in test)
    assert not np.array_equal(np.asarray(train[0]),np.asarray(cal[0]))


def test_benchmark(fitted):
    model,test=fitted
    records = []
    metrics,_=evaluate(model,test,records=records)
    assert [row["image"] for row in records] == [item[0] for item in test]
    assert all(row["review"] == (row["score"] > model.threshold) for row in records)
    for is_defect, counts in enumerate(metrics["confusion"]):
        for review, expected in enumerate(counts):
            assert sum((r["defect_type"] != "good") == is_defect and r["review"] == review
                       for r in records) == expected
    assert metrics['image_auroc']>.9 and metrics['pixel_ap']>.7
    assert sum(map(sum,metrics['confusion']))==len(test)


def test_save_load(fitted,tmp_path):
    model,_=fitted; p=tmp_path/'model.npz'; model.save(p); loaded=Detector.load(p)
    image,_=synthetic(1002,'scratch',128)
    s,h=model.predict(image); s2,h2=loaded.predict(image)
    assert h.shape==(128,128) and np.isfinite(h).all()
    assert s==pytest.approx(s2) and np.allclose(h,h2)
    assert model.threshold==loaded.threshold


def test_invalid_config_and_unfitted():
    with pytest.raises(ValueError): Config(size=63)
    with pytest.raises(RuntimeError): Detector().predict(synthetic(1)[0])


def test_api(fitted,tmp_path):
    model,_=fitted; p=tmp_path/'model.npz'; model.save(p)
    client=TestClient(create_app(p)); assert client.get('/health').json()['model_present']
    assert client.get('/').status_code==200
    b=io.BytesIO(); synthetic(999,'scratch')[0].save(b,format='PNG')
    response=client.post('/inspect',files={'file':('part.png',b.getvalue(),'image/png')})
    assert response.status_code==200 and response.json()['decision']=='REVIEW'
    assert response.json()['heatmap_png']
    assert client.post('/inspect',files={'file':('bad.png',b'not an image','image/png')}).status_code==400
    missing=TestClient(create_app(tmp_path/'missing.npz'))
    assert missing.post('/inspect',files={'file':('part.png',b.getvalue(),'image/png')}).status_code==503


def test_mvtec_layout(tmp_path):
    base=tmp_path/'bottle'
    for i in range(5):
        d=base/'train'/'good'; d.mkdir(parents=True,exist_ok=True); synthetic(i)[0].save(d/f'{i}.png')
    for kind in ('good','scratch'):
        d=base/'test'/kind; d.mkdir(parents=True); im,mask=synthetic(111,kind); im.save(d/'000.png')
        if kind!='good':
            d=base/'ground_truth'/kind; d.mkdir(parents=True); mask.save(d/'000_mask.png')
    train,cal,test=mvtec_splits(tmp_path,'bottle')
    assert (len(train),len(cal),len(test))==(4,1,2)
