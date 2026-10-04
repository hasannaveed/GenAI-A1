"""Unit tests for the data pipeline. Run from the repo root:  python -m pytest tests -q"""
import json
import os
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import common as C  # noqa: E402


def img():
    g = torch.Generator().manual_seed(0)
    return torch.rand(3, C.S, C.S, generator=g) * 0.8 + 0.1


def test_training_specs_within_ranges():
    rng = random.Random(1)
    seen = set()
    for _ in range(3000):
        sp = C.sample_spec(rng); seen.add(sp["type"])
        if sp["type"] == "salt_pepper": assert 0.02 <= sp["p"] <= 0.15
        if sp["type"] == "blur": assert sp["k"] in (3, 5, 7) and 0.5 <= sp["sigma"] <= 2.5
        if sp["type"] == "occlusion":
            assert 1 <= sp["n"] <= 3 and 0.10 <= sp["frac"] <= 0.35 and len(sp["rects"]) == sp["n"]
    assert seen == {"clean", "salt_pepper", "blur", "occlusion"}


def test_equal_probability_of_conditions():
    rng = random.Random(2); n = 8000
    counts = np.bincount([C.COND.index(C.sample_spec(rng)["type"]) for _ in range(n)], minlength=4) / n
    assert np.allclose(counts, 0.25, atol=0.02)


def test_salt_pepper_fraction_and_values():
    x = img(); sp = {"type": "salt_pepper", "p": 0.10, "seed": 5}
    y = C.apply_spec(x, sp)
    changed = (y != x).any(0).float().mean().item()
    assert 0.07 < changed < 0.11  # ~p (some pixels already equal black/white are unaffected)
    diff = (y != x).any(0)
    assert set(torch.unique(y[:, diff]).tolist()) <= {0.0, 1.0}
    assert torch.equal(y, C.apply_spec(x, sp))  # deterministic given the seed


def test_occlusion_area_matches_levels():
    for lv, (n, frac) in enumerate([(1, .10), (2, .20), (3, .35)]):
        areas = []
        for s in range(60):
            sp = C.fixed_spec(random.Random(s), 3, lv)
            m = torch.zeros(C.S, C.S, dtype=torch.bool)
            for x0, y0, x1, y1 in sp["rects"]: m[y0:y1, x0:x1] = True
            areas.append(m.float().mean().item()); assert len(sp["rects"]) == n
        assert abs(np.mean(areas) - frac) < 0.02, (lv, np.mean(areas))


def test_blur_levels_and_blur_reduces_gradient():
    x = img(); gx = lambda t: (t[:, :, 1:] - t[:, :, :-1]).abs().mean()
    for k, s in [(3, .7), (5, 1.5), (7, 2.5)]:
        assert gx(C.apply_spec(x, {"type": "blur", "k": k, "sigma": s})) < gx(x)


def test_manifests_are_deterministic_and_complete():
    a, b = C.make_manifest(5, "test", 42), C.make_manifest(5, "test", 42)
    assert json.dumps(a) == json.dumps(b) and len(a) == 50
    assert [m["cond"] for m in a[:10]] == [0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert [m["spec"].get("p") for m in a[1:4]] == [0.03, 0.08, 0.15]
    v = C.make_manifest(20, "val", 42); assert len(v) == 20 and all({"img", "cond", "level", "spec"} <= m.keys() for m in v)


def test_dataset_applies_manifest_exactly():
    images = (torch.rand(4, 3, C.S, C.S) * 255).to(torch.uint8)
    man = C.make_manifest(4, "test", 42)
    ds = C.RestorationDataset(images, manifest=man)
    xc, xt, c, lv = ds[1]
    assert c == 1 and lv == 1 and torch.equal(xc, C.apply_spec(xt, man[1]["spec"]))
    assert torch.equal(ds[1][0], ds[1][0])


def test_balanced_training_classes():
    images = (torch.rand(8, 3, C.S, C.S) * 255).to(torch.uint8)
    ds = C.RestorationDataset(images, idx=np.arange(8), balanced=True)
    labels = [ds[i][2] for i in range(16)]
    assert np.bincount(labels, minlength=4).tolist() == [4, 4, 4, 4]


def test_models_forward_shapes_and_bottleneck():
    x = torch.rand(2, 3, C.S, C.S)
    m = C.DAE(16, 8, 0.1).eval()
    assert m(x).shape == x.shape
    assert m.to_z(m.enc(x)).shape == (2, 8, 8, 8)  # genuine compressed latent (512 values vs 49152 pixels)
    clf = C.Classifier(8, 0.1, 3).eval(); assert clf(x).shape == (2, 4)
    moe = C.SoftMoE(clf, [C.DAE(16, 8) for _ in range(3)], 1.0).eval()
    out, w = moe(x); assert out.shape == x.shape and torch.allclose(w.sum(1), torch.ones(2), atol=1e-5)


def test_ssim_identity_and_ordering():
    x = img()[None]
    assert abs(C.ssim(x, x).item() - 1) < 1e-4
    assert C.ssim(x, (x + 0.2 * torch.randn_like(x)).clamp(0, 1)).item() < 0.99
