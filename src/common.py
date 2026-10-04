"""Shared code for Tasks 1-3: Oxford-IIIT Pet preparation, runtime corruptions, deterministic manifests,
models (DAE, classifier, soft MoE), SSIM/metrics and ONNX helpers."""
import json
import math
import os
import random
import tarfile
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split

SEED = 42
S = 128
COND = ["clean", "salt_pepper", "blur", "occlusion"]  # class ids 0..3 (also gate branch order)
LEVEL_NAMES = ["none", "low", "medium", "high"]
TEST_LEVELS = {
    "salt_pepper": [{"p": 0.03}, {"p": 0.08}, {"p": 0.15}],
    "blur": [{"k": 3, "sigma": 0.7}, {"k": 5, "sigma": 1.5}, {"k": 7, "sigma": 2.5}],
    "occlusion": [{"n": 1, "frac": 0.10}, {"n": 2, "frac": 0.20}, {"n": 3, "frac": 0.35}],
}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data preparation
def prepare_pets(root, out_npz, download=True):
    """Download (optional) + extract Oxford-IIIT Pet, resize all images to 128x128 RGB, keep official
    trainval/test lists. Output npz: x_trainval, x_test (uint8 N,128,128,3), names_*."""
    from PIL import Image
    os.makedirs(root, exist_ok=True)
    base = "https://thor.robots.ox.ac.uk/~vgg/data/pets/"
    for f in ("images.tar.gz", "annotations.tar.gz"):
        p = os.path.join(root, f)
        if not os.path.exists(os.path.join(root, "images" if f.startswith("images") else "annotations")):
            if not os.path.exists(p):
                assert download, f"{p} missing"
                print("downloading", f, flush=True)
                urllib.request.urlretrieve(base + f, p)
            with tarfile.open(p) as t:
                t.extractall(root)
    arrays = {}
    for split in ("trainval", "test"):
        names = [l.split()[0] for l in open(os.path.join(root, "annotations", f"{split}.txt")) if l.strip()]
        ims = [np.asarray(Image.open(os.path.join(root, "images", n + ".jpg")).convert("RGB").resize((S, S), Image.BICUBIC)) for n in names]
        arrays["x_" + split] = np.stack(ims)
        arrays["names_" + split] = np.array(names)
        print(split, len(names), flush=True)
    np.savez(out_npz, **arrays)


def load_pets(npz):
    d = np.load(npz)
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,128,128
    tv, te = to_t(d["x_trainval"]), to_t(d["x_test"])
    idx = np.arange(len(tv))
    tr, va = train_test_split(idx, test_size=0.2, random_state=SEED)  # 80/20, seed 42 (same for Tasks 1-3)
    return tv, tr, va, te


# ----------------------------------------------------------------------------- corruptions
def sample_rects(rng, n, frac):
    total = frac * S * S
    if n == 1:
        shares = [1.0]
    else:
        w = [rng.uniform(0.5, 1.5) for _ in range(n)]; shares = [v / sum(w) for v in w]
    rects = []
    for sh in shares:
        a = total * sh
        for _ in range(200):
            ar = rng.uniform(0.5, 2.0)
            w_ = min(max(int(round(math.sqrt(a * ar))), 2), S); h_ = min(max(int(round(a / w_)), 2), S)
            x0, y0 = rng.randint(0, S - w_), rng.randint(0, S - h_)
            r = (x0, y0, x0 + w_, y0 + h_)
            if all(r[2] <= q[0] or q[2] <= r[0] or r[3] <= q[1] or q[3] <= r[1] for q in rects):  # keep non-overlapping
                break
        rects.append(r)
    return rects


def sample_spec(rng, cond=None):
    """Sample a corruption spec with the *training* configuration of the assignment."""
    c = rng.randrange(4) if cond is None else cond
    if c == 0:
        return {"type": "clean"}
    if c == 1:
        return {"type": "salt_pepper", "p": rng.uniform(0.02, 0.15), "seed": rng.getrandbits(31)}
    if c == 2:
        return {"type": "blur", "k": rng.choice([3, 5, 7]), "sigma": rng.uniform(0.5, 2.5)}
    n, frac = rng.randint(1, 3), rng.uniform(0.10, 0.35)
    return {"type": "occlusion", "n": n, "frac": frac, "rects": sample_rects(rng, n, frac)}


def fixed_spec(rng, cond, level):
    """Deterministic test spec: cond in 1..3, level in 0..2."""
    t = COND[cond]; p = dict(TEST_LEVELS[t][level])
    if t == "salt_pepper":
        return {"type": t, **p, "seed": rng.getrandbits(31)}
    if t == "blur":
        return {"type": t, **p}
    return {"type": t, **p, "rects": sample_rects(rng, p["n"], p["frac"])}


def severity_bin(spec):
    """1/2/3 = low/medium/high. Tertiles of the training range; fixed test levels map to 1,2,3 exactly."""
    t = spec["type"]
    if t == "clean":
        return 0
    v, lo, hi = {"salt_pepper": (spec.get("p"), 0.02, 0.15), "blur": (spec.get("sigma"), 0.5, 2.5),
                 "occlusion": (spec.get("frac"), 0.10, 0.35)}[t]
    return 1 + min(2, int(3 * (v - lo) / (hi - lo + 1e-9)))


def apply_spec(img, spec):
    """img float [3,H,W] in [0,1] -> corrupted copy."""
    t = spec["type"]
    if t == "clean":
        return img
    if t == "salt_pepper":
        g = torch.Generator().manual_seed(int(spec["seed"]))
        m = torch.rand(S, S, generator=g) < spec["p"]
        v = (torch.rand(S, S, generator=g) < 0.5).float()
        out = img.clone(); out[:, m] = v[m]
        return out
    if t == "blur":
        return TF.gaussian_blur(img[None], [spec["k"], spec["k"]], [spec["sigma"], spec["sigma"]])[0]
    out = img.clone()
    for x0, y0, x1, y1 in spec["rects"]:
        out[:, y0:y1, x0:x1] = 0.0
    return out


def make_manifest(n_images, kind, seed):
    """kind='val': one random corruption per image (training distribution). kind='test': clean + 3 levels x 3 corruptions."""
    man = []
    for i in range(n_images):
        rng = random.Random(seed * 100003 + i)
        if kind == "val":
            sp = sample_spec(rng)
            man.append({"img": i, "cond": COND.index(sp["type"]), "level": severity_bin(sp), "spec": sp})
        else:
            man.append({"img": i, "cond": 0, "level": 0, "spec": {"type": "clean"}})
            for c in (1, 2, 3):
                for lv in range(3):
                    man.append({"img": i, "cond": c, "level": lv + 1, "spec": fixed_spec(rng, c, lv)})
    return man


class RestorationDataset(torch.utils.data.Dataset):
    """Runtime corruption (train) or manifest-driven deterministic corruption (val/test).
    Returns (corrupted, clean, cond_label, level)."""

    def __init__(self, images, idx=None, manifest=None, cond=None, balanced=False, length=None):
        self.images, self.idx, self.manifest, self.cond, self.balanced = images, idx, manifest, cond, balanced
        self.n = len(manifest) if manifest is not None else (length or len(idx))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.manifest is not None:
            m = self.manifest[i]
            clean = self.images[m["img"] if self.idx is None else self.idx[m["img"]]].float() / 255.0
            return apply_spec(clean, m["spec"]), clean, m["cond"], m["level"]
        j = random.randrange(len(self.idx))  # fresh random image + fresh corruption every load
        clean = self.images[self.idx[j]].float() / 255.0
        cond = self.cond if self.cond is not None else (i % 4 if self.balanced else None)
        sp = sample_spec(random, cond)
        return apply_spec(clean, sp), clean, COND.index(sp["type"]), severity_bin(sp)


def make_loader(ds, bs, shuffle=False, workers=2):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=False,
                                       persistent_workers=workers > 0, pin_memory=DEV.type == "cuda")


# ----------------------------------------------------------------------------- losses / metrics
def _gauss(win=11, sigma=1.5):
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b, per_sample=False):
    """SSIM, 11x11 gaussian window, images in [0,1]."""
    C = a.shape[1]
    w = _gauss().to(a.device).expand(C, 1, -1, -1)
    f = lambda t: F.conv2d(t, w, padding=5, groups=C)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return m.mean((1, 2, 3)) if per_sample else m.mean()


def l1_ssim_loss(out, tgt, alpha):
    return alpha * F.l1_loss(out, tgt) + (1 - alpha) * (1 - ssim(out, tgt))


@torch.no_grad()
def per_sample_metrics(out, tgt):
    mse = ((out - tgt) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
    return {"psnr": (-10 * torch.log10(mse)), "ssim": ssim(out, tgt, True), "l1": (out - tgt).abs().mean((1, 2, 3))}


# ----------------------------------------------------------------------------- models
def cbr(i, o, k=3, s=1):
    return [nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]


class DAE(nn.Module):
    """Conv encoder (128->8, channels b..8b) -> spatial bottleneck of K channels at 8x8 (K*64 values, no skips)
    -> conv decoder back to 128x128 RGB."""

    def __init__(self, base=32, latent=32, dropout=0.1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        enc, i = [], 3
        for o in c:
            enc += cbr(i, o, 3, 2) + cbr(o, o, 3, 1); i = o
        self.enc = nn.Sequential(*enc)
        self.to_z = nn.Sequential(nn.Conv2d(c[3], latent, 1), nn.Dropout2d(dropout))
        self.from_z = nn.Sequential(nn.Conv2d(latent, c[3], 1), nn.BatchNorm2d(c[3]), nn.ReLU(True))
        dec, i = [], c[3]
        for o in (c[2], c[1], c[0], c[0]):
            dec += [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]; i = o
        self.dec = nn.Sequential(*dec, nn.Conv2d(i, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.from_z(self.to_z(self.enc(x))))


class Classifier(nn.Module):
    def __init__(self, base=32, dropout=0.3, blocks=4):
        super().__init__()
        layers, i = [], 3
        for b in range(blocks):
            o = base * 2 ** min(b, 3)
            layers += cbr(i, o) + cbr(o, o) + [nn.MaxPool2d(2)]; i = o
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout))
        self.fc = nn.Linear(i, 4)

    def forward(self, x):
        return self.fc(self.f(x))


class SoftMoE(nn.Module):
    """w = softmax(G(x)/tau) over [identity, salt, blur, occlusion]; out = w0*x + sum_k w_k A_k(x)."""

    def __init__(self, gate, experts, tau=1.0):
        super().__init__()
        self.gate, self.experts, self.tau = gate, nn.ModuleList(experts), tau

    def forward(self, x, return_logits=False):
        logits = self.gate(x)
        w = torch.softmax(logits / self.tau, 1)
        out = w[:, 0, None, None, None] * x
        for k, e in enumerate(self.experts):
            out = out + w[:, k + 1, None, None, None] * e(x)
        return (out, w, logits) if return_logits else (out, w)


class HardRouted(nn.Module):
    """Predicted-routing inference (classifier -> argmax -> expert; identity bypass for clean)."""

    def __init__(self, clf, experts):
        super().__init__()
        self.clf, self.experts = clf, nn.ModuleList(experts)

    def forward(self, x, oracle=None):
        p = torch.softmax(self.clf(x), 1)
        r = p.argmax(1) if oracle is None else oracle
        out = x.clone()
        for k, e in enumerate(self.experts):
            m = r == k + 1
            if m.any():
                out[m] = e(x[m])
        return out, p, r


# ----------------------------------------------------------------------------- evaluation helpers
@torch.no_grad()
def run_manifest(fn, loader, pass_cond=False):
    """fn(corrupted[, true_cond])->(recon, *extras). Returns dict of per-sample numpy arrays (loader order)."""
    res = {"psnr": [], "ssim": [], "l1": [], "cond": [], "level": [], "in_psnr": []}
    ex = []
    for xc, xt, c, lv in loader:
        xc, xt = xc.to(DEV), xt.to(DEV)
        o = fn(xc, c.to(DEV)) if pass_cond else fn(xc); recon = o[0] if isinstance(o, tuple) else o
        recon = recon.clamp(0, 1)
        m = per_sample_metrics(recon, xt)
        for k in ("psnr", "ssim", "l1"):
            res[k].append(m[k].cpu())
        res["in_psnr"].append(per_sample_metrics(xc, xt)["psnr"].cpu())
        res["cond"].append(c); res["level"].append(lv)
        if isinstance(o, tuple):
            ex.append([t.cpu() for t in o[1:]])
    out = {k: torch.cat(v).numpy() for k, v in res.items()}
    if ex:
        out["extras"] = [torch.cat([e[j] for e in ex]).numpy() for j in range(len(ex[0]))]
    return out


def summarize(res):
    """Mean PSNR/SSIM/L1 per (condition, severity) and per condition."""
    rows = []
    for c in range(4):
        for lv in ([0] if c == 0 else [1, 2, 3, None]):
            m = (res["cond"] == c) & ((res["level"] == lv) if lv is not None else True)
            if m.sum():
                rows.append({"condition": COND[c], "severity": "all" if lv is None else LEVEL_NAMES[lv], "n": int(m.sum()),
                             "psnr": float(res["psnr"][m].mean()), "ssim": float(res["ssim"][m].mean()), "l1": float(res["l1"][m].mean()),
                             "input_psnr": float(res["in_psnr"][m].mean())})
    m = np.ones(len(res["cond"]), bool)
    rows.append({"condition": "ALL", "severity": "all", "n": int(m.sum()), "psnr": float(res["psnr"].mean()), "ssim": float(res["ssim"].mean()),
                 "l1": float(res["l1"].mean()), "input_psnr": float(res["in_psnr"].mean())})
    return rows


# ----------------------------------------------------------------------------- ONNX
def export_onnx(model, path, example, names_in, names_out, dynamic=True):
    model = model.cpu().eval()
    dyn = {n: {0: "batch"} for n in names_in + names_out} if dynamic else None
    torch.onnx.export(model, example, path, input_names=names_in, output_names=names_out, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(*example)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    got = sess.run(None, {n: e.numpy() for n, e in zip(names_in, example)})
    return max(float(np.abs(r.numpy() - g).max()) for r, g in zip(ref, got))
