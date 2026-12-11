"""Small deterministic tests; no dataset or pretrained weights required."""
from pathlib import Path

import numpy as np
import pytest

from inspectai.model import Config, Detector, patch_score
from scripts.ablation import fit_streaming, metrics, selection_key, split_paths


def test_patch_score():
    x = np.arange(100, dtype=float).reshape(10, 10)
    assert patch_score(x, 0) == 99
    assert patch_score(x, .01) == 99
    assert patch_score(x, .05) == 97
    assert patch_score(x, 1) == 49.5
    with pytest.raises(ValueError):
        patch_score(x, -1)


def test_config_defaults_and_validation():
    assert Config().layers == "2,3"
    assert Config().top_fraction == .01
    with pytest.raises(ValueError):
        Config(layers="4")
    with pytest.raises(ValueError):
        Config(top_fraction=1.1)


def test_streaming_matches_original(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(42)
    paths = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    from inspectai.data import read_image
    config = Config(size=64, bank_size=16)
    a = Detector(config).fit([read_image(p) for p in paths])
    b = fit_streaming(Detector(config), paths)
    assert np.allclose(a.mean, b.mean, atol=1e-6)
    assert np.allclose(a.scale, b.scale, atol=1e-6)
    assert np.allclose(a.distances(read_image(paths[0])),
                       b.distances(read_image(paths[0])), atol=1e-4)


def test_selection_respects_false_alarm_constraint():
    a = dict(fpr=.05, recall=.8, auroc=.9, median_ms=20)
    b = dict(fpr=.2, recall=1., auroc=.99, median_ms=10)
    assert selection_key(a) > selection_key(b)
    rows = [dict(kind="good", scores={.01: .2}, latency_ms=1),
            dict(kind="good", scores={.01: .6}, latency_ms=2),
            dict(kind="scratch", scores={.01: .8}, latency_ms=3),
            dict(kind="scratch", scores={.01: .4}, latency_ms=4)]
    result = metrics(rows, .01, .5)
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (1, 1, 1, 1)


def test_split_is_deterministic_and_disjoint(tmp_path):
    from scripts.benchmark_mvtec import COUNTS
    train, good, defective = COUNTS["metal_nut"]
    for folder, n in (("train/good", train), ("test/good", good),
                      ("test/scratch", defective)):
        base = tmp_path / "metal_nut" / folder
        base.mkdir(parents=True)
        for i in range(n):
            (base / f"{i:03}.png").touch()
    splits = split_paths(tmp_path, "metal_nut", 42)
    assert splits == split_paths(tmp_path, "metal_nut", 42)
    assert len(set().union(*map(set, splits))) == train + good + defective
    assert sum(map(len, splits)) == train + good + defective
    assert len(splits[1]) == 44
