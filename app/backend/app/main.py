"""FastAPI backend: validates uploads, preprocesses to 128x128 RGB, applies optional runtime corruption,
runs the exported ONNX models with onnxruntime and returns images + routing/timing information."""
import base64
import io
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

S = 128
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
MAX_BYTES = 10 * 1024 * 1024
COND = ["clean", "salt_pepper", "blur", "occlusion"]
EXPERT_FILES = ["expert_salt_pepper.onnx", "expert_blur.onnx", "expert_occlusion.onnx"]
MODEL_FILES = {"universal": "universal_dae.onnx", "classifier": "classifier.onnx", "soft_moe": "soft_moe.onnx",
               "generator": "generator.onnx", **{f"expert_{i}": f for i, f in enumerate(EXPERT_FILES)}}
SEVERITY = {  # identical to the fixed test levels used in the assignment
    "salt_pepper": {"low": {"p": 0.03}, "medium": {"p": 0.08}, "high": {"p": 0.15}},
    "blur": {"low": {"k": 3, "sigma": 0.7}, "medium": {"k": 5, "sigma": 1.5}, "high": {"k": 7, "sigma": 2.5}},
    "occlusion": {"low": {"n": 1, "frac": 0.10}, "medium": {"n": 2, "frac": 0.20}, "high": {"n": 3, "frac": 0.35}},
}
STYLES = ["Style 1", "Style 2", "Style 3"]

app = FastAPI(title="GenAI A1 - Restoration & Face-to-Sketch API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_sessions = {}


def session(key):
    if key not in _sessions:
        path = MODELS_DIR / MODEL_FILES[key]
        if not path.exists():
            raise HTTPException(503, f"Model file missing: {path.name}. Place trained ONNX models in {MODELS_DIR}.")
        so = ort.SessionOptions(); so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        _sessions[key] = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return _sessions[key]


# ----------------------------------------------------------------------------- image helpers
async def read_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ("image/jpeg", "image/png", "image/webp", "image/bmp"):
        raise HTTPException(415, f"Unsupported file type '{file.content_type}'. Upload a JPEG, PNG, WEBP or BMP image.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        im = Image.open(io.BytesIO(data)); im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "File is not a readable image.")
    if min(im.size) < 16:
        raise HTTPException(400, "Image too small (minimum 16x16).")
    return np.asarray(im.convert("RGB").resize((S, S), Image.BICUBIC), dtype=np.float32) / 255.0  # HWC [0,1]


def to_b64(img):
    a = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def error_map(a, b):
    e = np.clip(np.abs(a - b).mean(2) / 0.5, 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((e * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB) / 255.0


def psnr(a, b):
    mse = max(float(((a - b) ** 2).mean()), 1e-10)
    return -10 * math.log10(mse)


def nchw(img):
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None]).astype(np.float32)


def hwc(out):
    return np.clip(out[0].transpose(1, 2, 0), 0, 1)


# ----------------------------------------------------------------------------- corruptions (same definitions as training)
def make_rects(rng, n, frac):
    total, rects = frac * S * S, []
    w = [rng.uniform(0.5, 1.5) for _ in range(n)]; shares = [v / sum(w) for v in w]
    for sh in shares:
        a = total * sh
        for _ in range(200):
            ar = rng.uniform(0.5, 2.0)
            w_ = min(max(int(round(math.sqrt(a * ar))), 2), S); h_ = min(max(int(round(a / w_)), 2), S)
            x0, y0 = rng.randint(0, S - w_), rng.randint(0, S - h_)
            r = (x0, y0, x0 + w_, y0 + h_)
            if all(r[2] <= q[0] or q[2] <= r[0] or r[3] <= q[1] or q[3] <= r[1] for q in rects):
                break
        rects.append(r)
    return rects


def corrupt(img, kind, severity, seed):
    if kind == "none":
        return img, {"type": "none"}
    if kind not in SEVERITY or severity not in SEVERITY["blur"]:
        raise HTTPException(422, "corruption must be none|salt_pepper|blur|occlusion and severity low|medium|high.")
    cfg = dict(SEVERITY[kind][severity]); out = img.copy(); rng = random.Random(seed)
    if kind == "salt_pepper":
        g = np.random.default_rng(seed)
        m = g.random((S, S)) < cfg["p"]; v = (g.random((S, S)) < 0.5).astype(np.float32)
        out[m] = v[m][:, None]
    elif kind == "blur":
        out = cv2.GaussianBlur(out, (cfg["k"], cfg["k"]), cfg["sigma"], borderType=cv2.BORDER_REFLECT_101)
    else:
        cfg["rects"] = make_rects(rng, cfg["n"], cfg["frac"])
        for x0, y0, x1, y1 in cfg["rects"]:
            out[y0:y1, x0:x1] = 0
    return out, {"type": kind, "severity": severity, "seed": seed, **cfg}


async def prepare(file, corruption, severity, seed, pre_corrupted):
    clean = await read_image(file)
    if pre_corrupted:  # user uploaded an already corrupted image: no reference available
        return None, clean, {"type": "user-supplied (already corrupted)"}
    seed = random.randrange(2 ** 31) if seed is None else seed
    x, cfg = corrupt(clean, corruption, severity, seed)
    return clean, x, cfg


def result_images(clean, x, restored):
    d = {"input": to_b64(x), "restored": to_b64(restored)}
    if clean is not None:
        d["clean"] = to_b64(clean); d["error_map"] = to_b64(error_map(restored, clean))
        d["metrics"] = {"psnr_input": round(psnr(x, clean), 2), "psnr_restored": round(psnr(restored, clean), 2)}
    return d


# ----------------------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    present = {k: (MODELS_DIR / f).exists() for k, f in MODEL_FILES.items()}
    return {"status": "ok" if all(present.values()) else "degraded", "models_dir": str(MODELS_DIR), "models": present,
            "providers": ort.get_available_providers()}


@app.post("/api/restore/universal")
async def restore_universal(file: UploadFile = File(...), corruption: str = Form("none"), severity: str = Form("medium"),
                            seed: int | None = Form(None), pre_corrupted: bool = Form(False)):
    sess = session("universal")
    clean, x, cfg = await prepare(file, corruption, severity, seed, pre_corrupted)
    t0 = time.perf_counter()
    out = sess.run(None, {"image": nchw(x)})[0]
    ms = (time.perf_counter() - t0) * 1000
    return {"task": "universal", "corruption": cfg, "inference_ms": round(ms, 2), **result_images(clean, x, hwc(out))}


@app.post("/api/restore/hard")
async def restore_hard(file: UploadFile = File(...), corruption: str = Form("none"), severity: str = Form("medium"),
                       seed: int | None = Form(None), pre_corrupted: bool = Form(False)):
    clf = session("classifier")
    clean, x, cfg = await prepare(file, corruption, severity, seed, pre_corrupted)
    t0 = time.perf_counter()
    probs = clf.run(None, {"image": nchw(x)})[0][0]
    r = int(np.argmax(probs))
    if r == 0:  # identity bypass for clean
        restored, expert = x, "identity (bypass)"
    else:
        restored = hwc(session(f"expert_{r - 1}").run(None, {"image": nchw(x)})[0]); expert = COND[r] + " specialist"
    ms = (time.perf_counter() - t0) * 1000
    return {"task": "hard", "corruption": cfg, "inference_ms": round(ms, 2), "probabilities": dict(zip(COND, map(float, probs))),
            "predicted": COND[r], "selected_expert": expert, **result_images(clean, x, restored)}


@app.post("/api/restore/soft")
async def restore_soft(file: UploadFile = File(...), corruption: str = Form("none"), severity: str = Form("medium"),
                       seed: int | None = Form(None), pre_corrupted: bool = Form(False)):
    sess = session("soft_moe")
    clean, x, cfg = await prepare(file, corruption, severity, seed, pre_corrupted)
    t0 = time.perf_counter()
    out, w = sess.run(None, {"image": nchw(x)})
    ms = (time.perf_counter() - t0) * 1000
    w = w[0]; names = ["identity", "salt_pepper", "blur", "occlusion"]
    order = np.argsort(-w)
    return {"task": "soft", "corruption": cfg, "inference_ms": round(ms, 2), "weights": dict(zip(names, map(float, w))),
            "dominant_expert": names[int(order[0])], "contributing": [names[i] for i in order if w[i] >= 0.15],
            **result_images(clean, x, hwc(out))}


@app.post("/api/sketch")
async def sketch(file: UploadFile = File(...), style: int = Form(0)):
    if style not in (0, 1, 2):
        raise HTTPException(422, "style must be 0, 1 or 2 (Style 1-3).")
    sess = session("generator")
    photo = await read_image(file)
    t0 = time.perf_counter()
    out = sess.run(None, {"photo": nchw(photo * 2 - 1), "style": np.array([style], dtype=np.int64)})[0]
    ms = (time.perf_counter() - t0) * 1000
    sk = np.clip((out[0].transpose(1, 2, 0) + 1) / 2, 0, 1)
    return {"task": "sketch", "style": STYLES[style], "inference_ms": round(ms, 2), "photo": to_b64(photo), "sketch": to_b64(sk)}
