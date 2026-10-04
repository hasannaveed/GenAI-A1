"""API tests. Run from app/backend with trained (or any shape-compatible) ONNX files in $MODELS_DIR:
    MODELS_DIR=../../models pytest -q
"""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MODEL_FILES, MODELS_DIR, app

client = TestClient(app)
needs_models = pytest.mark.skipif(not all((MODELS_DIR / f).exists() for f in MODEL_FILES.values()), reason="ONNX models not present")


def img_bytes(fmt="JPEG", size=(300, 200)):
    b = io.BytesIO(); Image.new("RGB", size, (120, 90, 60)).save(b, fmt); return b.getvalue()


def test_health():
    r = client.get("/api/health"); assert r.status_code == 200 and "models" in r.json()


@needs_models
@pytest.mark.parametrize("ep", ["universal", "hard", "soft"])
@pytest.mark.parametrize("corr", ["none", "salt_pepper", "blur", "occlusion"])
def test_restore(ep, corr):
    r = client.post(f"/api/restore/{ep}", files={"file": ("x.jpg", img_bytes(), "image/jpeg")}, data={"corruption": corr, "severity": "high", "seed": 1})
    j = r.json(); assert r.status_code == 200 and j["restored"].startswith("data:image/png") and j["inference_ms"] > 0
    if ep == "hard": assert abs(sum(j["probabilities"].values()) - 1) < 1e-4
    if ep == "soft": assert abs(sum(j["weights"].values()) - 1) < 1e-4


@needs_models
def test_sketch_all_styles():
    for s in range(3):
        assert client.post("/api/sketch", files={"file": ("x.png", img_bytes("PNG"), "image/png")}, data={"style": s}).status_code == 200


def test_validation():
    f = lambda ct, b: {"file": ("x", b, ct)}
    assert client.post("/api/sketch", files=f("text/plain", b"hi"), data={"style": 0}).status_code == 415
    assert client.post("/api/sketch", files=f("image/jpeg", b"junk"), data={"style": 0}).status_code in (400, 503)
    assert client.post("/api/restore/universal", files=f("image/jpeg", img_bytes()), data={"corruption": "fog"}).status_code in (422, 503)
