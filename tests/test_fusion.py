import numpy as np
import pytest
from scripts.fusion import calibration_threshold, normalized_score


def test_order_statistic():
    assert calibration_threshold(np.arange(20)) == (18.,19)
    assert calibration_threshold(np.arange(10)) == (9.,10)
    with pytest.raises(ValueError):
        calibration_threshold([1,2],.1)


def test_fusion():
    assert normalized_score(2.,1.,.75)==pytest.approx(1.75)
    assert normalized_score(2.,1.,None)==2.
    assert normalized_score(2.,1.,1.)==2.
    assert normalized_score(2.,1.,0.)==1.
