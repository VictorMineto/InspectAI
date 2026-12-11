import numpy as np
import pytest
from PIL import Image
from inspectai.patchcore import PatchCoreConfig
from inspectai.robustness import CONDITIONS, perturb
from scripts.industrial_benchmark import fused_rows


def test_perturbations_reproducible():
    image=Image.fromarray(np.random.default_rng(42).integers(0,256,(32,48,3),dtype=np.uint8))
    for condition in CONDITIONS:
        a=perturb(image,condition,"good/000")
        b=perturb(image,condition,"good/000")
        assert a.size==image.size and a.mode=="RGB"
        assert np.array_equal(a,b)
    assert np.array_equal(perturb(image,"clean","good/000"),image)
    assert not np.array_equal(perturb(image,"noise_15","good/000"),image)
    assert not np.array_equal(perturb(image,"noise_15","good/000"),perturb(image,"noise_15","good/001"))


def test_backbone_config():
    assert PatchCoreConfig().backbone=="wide_resnet50_2"
    assert PatchCoreConfig(backbone="resnet18").backbone=="resnet18"
    with pytest.raises(ValueError):
        PatchCoreConfig(backbone="invalid")


def test_pair_and_threshold():
    base=dict(image="good/000",kind="good",split="holdout",condition="clean")
    t=dict(base,score=4.,threshold=2.,latency_ms=2.)
    p=dict(base,score=1.,threshold=1.,latency_ms=5.)
    result=fused_rows([t],[p],.75,"fusion",1.5)[0]
    assert result["score"]==1.75 and result["review"]
    assert result["latency_ms"]==7.
    with pytest.raises(ValueError):
        fused_rows([t],[dict(p,image="good/001")],.5,"fusion",1.)
