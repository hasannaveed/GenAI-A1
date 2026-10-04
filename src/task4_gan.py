"""Task 4: style-conditioned face-to-sketch cGAN (U-Net generator + PatchGAN discriminator) on FS2K.

Self-contained so it can run on Kaggle or locally:
    python task4_gan.py --data fs2k_128.npz --out out --trials 12 --trial_epochs 15 --final_epochs 150
Stages: (1) Optuna search with short runs, (2) full retrain with best params, (3) ONNX export + parity check.
Everything is logged to MLflow (file store under --out/mlruns).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

SEED = 42
NUM_STYLES = 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
def load_splits(path):
    d = np.load(path)
    photo, sketch, style = d["photo_train"], d["sketch_train"], d["style_train"]
    idx = np.arange(len(style))
    tr, va = train_test_split(idx, test_size=0.15, random_state=SEED, stratify=style)  # 15% val, stratified by style
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)  # [-1, 1]
    sp = lambda i: (to_t(photo[i]), to_t(sketch[i]), torch.from_numpy(style[i]))
    return sp(tr), sp(va), (to_t(d["photo_test"]), to_t(d["sketch_test"]), torch.from_numpy(d["style_test"]))


def paired_augment(x, y):
    """Identical spatial augmentation on photo x and sketch y (batch tensors on device)."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None, None], y.flip(-1), y)
    # random translation (same shift for both members, per batch) via reflect-pad + crop
    p = 8
    dx, dy = np.random.randint(0, 2 * p + 1, 2)
    xy = F.pad(torch.cat([x, y], 1), (p, p, p, p), mode="reflect")[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]
    return xy[:, :3], xy[:, 3:]


# ----------------------------------------------------------------------------- models
def down(i, o, norm=True):
    layers = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(o))
    layers.append(nn.LeakyReLU(0.2, True))
    return nn.Sequential(*layers)


def up(i, o, dropout=0.0):
    layers = [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    """128x128 U-Net. Style embedding is (a) tiled into an input map and (b) concatenated at the 2x2 bottleneck."""

    def __init__(self, base=64, emb_dim=16, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(NUM_STYLES, emb_dim)
        c = [base, base * 2, base * 4, base * 8, base * 8, base * 8]
        self.d1 = down(3 + emb_dim, c[0], norm=False)  # 64
        self.d2 = down(c[0], c[1])  # 32
        self.d3 = down(c[1], c[2])  # 16
        self.d4 = down(c[2], c[3])  # 8
        self.d5 = down(c[3], c[4])  # 4
        self.d6 = down(c[4], c[5])  # 2
        self.u1 = up(c[5] + emb_dim, c[4], dropout)  # 4
        self.u2 = up(c[4] * 2, c[3], dropout)  # 8
        self.u3 = up(c[3] * 2, c[2], dropout)  # 16
        self.u4 = up(c[2] * 2, c[1])  # 32
        self.u5 = up(c[1] * 2, c[0])  # 64
        self.out = nn.Sequential(nn.ConvTranspose2d(c[0] * 2, 3, 4, 2, 1), nn.Tanh())  # 128

    def forward(self, x, s):
        e = self.emb(s)
        h1 = self.d1(torch.cat([x, e[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1))
        h2 = self.d2(h1); h3 = self.d3(h2); h4 = self.d4(h3); h5 = self.d5(h4); h6 = self.d6(h5)
        z = torch.cat([h6, e[:, :, None, None].expand(-1, -1, h6.shape[2], h6.shape[3])], 1)
        y = self.u1(z)
        y = self.u2(torch.cat([y, h5], 1))
        y = self.u3(torch.cat([y, h4], 1))
        y = self.u4(torch.cat([y, h3], 1))
        y = self.u5(torch.cat([y, h2], 1))
        return self.out(torch.cat([y, h1], 1))


class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN: input = photo | sketch | style-embedding map. Outputs a grid of logits."""

    def __init__(self, base=64, emb_dim=16):
        super().__init__()
        self.emb = nn.Embedding(NUM_STYLES, emb_dim)
        self.net = nn.Sequential(
            down(6 + emb_dim, base, norm=False),  # 64
            down(base, base * 2),  # 32
            down(base * 2, base * 4),  # 16
            nn.Conv2d(base * 4, base * 8, 4, 1, 1, bias=False), nn.BatchNorm2d(base * 8), nn.LeakyReLU(0.2, True),  # 15
            nn.Conv2d(base * 8, 1, 4, 1, 1),  # 14x14 patch logits
        )

    def forward(self, x, y, s):
        e = self.emb(s)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        return self.net(torch.cat([x, y, e], 1))


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------- metrics
def _gauss(win=11, sigma=1.5):
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b):
    """SSIM for images in [-1,1]; mean over channels/pixels."""
    a, b = (a + 1) / 2, (b + 1) / 2
    C = a.shape[1]
    w = _gauss().to(a.device).expand(C, 1, -1, -1)
    f = lambda t: F.conv2d(t, w, padding=5, groups=C)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean()


def psnr(a, b):
    mse = (((a + 1) / 2 - (b + 1) / 2) ** 2).mean().clamp_min(1e-10)
    return (-10 * torch.log10(mse)).item()


@torch.no_grad()
def evaluate(G, data, bs=64):
    G.eval()
    x, y, s = data
    l1 = ss = ps = n = 0
    for i in range(0, len(x), bs):
        xb, yb, sb = x[i:i + bs].to(DEV), y[i:i + bs].to(DEV), s[i:i + bs].to(DEV)
        g = G(xb, sb); k = len(xb)
        l1 += F.l1_loss(g, yb).item() * k; ss += ssim(g, yb).item() * k; ps += psnr(g, yb) * k; n += k
    G.train()
    return {"val_l1": l1 / n, "val_ssim": ss / n, "val_psnr": ps / n}


# ----------------------------------------------------------------------------- training
def train(params, tr, va, epochs, mlflow=None, log_every=None, fixed=None, trial=None, out_dir=None):
    torch.manual_seed(SEED); np.random.seed(SEED)
    G = UNetGenerator(params["base"], params["emb_dim"], params["dropout"]).to(DEV)
    D = PatchDiscriminator(params["base"], params["emb_dim"]).to(DEV)
    G.apply(init_weights); D.apply(init_weights)
    oG = torch.optim.Adam(G.parameters(), lr=params["lr_g"], betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=params["lr_d"], betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    x, y, s = [t.to(DEV) for t in tr]
    n, bs, lam = len(x), params["batch_size"], params["lambda_l1"]
    best = {"val_l1": 1e9}
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEV)
        acc = {"d_real": 0, "d_fake": 0, "g_adv": 0, "g_l1": 0}; nb = 0
        for i in range(0, n - bs + 1, bs):  # drop last partial batch (BatchNorm safety)
            idx = perm[i:i + bs]
            xb, yb = paired_augment(x[idx], y[idx]); sb = s[idx]
            fake = G(xb, sb)
            # --- discriminator
            pr, pf = D(xb, yb, sb), D(xb, fake.detach(), sb)
            d_real = bce(pr, torch.ones_like(pr)); d_fake = bce(pf, torch.zeros_like(pf))
            oD.zero_grad(set_to_none=True); (0.5 * (d_real + d_fake)).backward(); oD.step()
            # --- generator
            pf = D(xb, fake, sb)
            g_adv = bce(pf, torch.ones_like(pf)); g_l1 = F.l1_loss(fake, yb)
            oG.zero_grad(set_to_none=True); (g_adv + lam * g_l1).backward(); oG.step()
            for k, v in zip(acc, (d_real, d_fake, g_adv, g_l1)):
                acc[k] += v.item()
            nb += 1
        acc = {k: v / nb for k, v in acc.items()}
        m = evaluate(G, va)
        if m["val_l1"] < best["val_l1"]:
            best = {**m, "epoch": ep}
            if out_dir:
                torch.save(G.state_dict(), os.path.join(out_dir, "generator_best.pt"))
        if mlflow:
            mlflow.log_metrics({**acc, **m}, step=ep)
            if fixed is not None and log_every and (ep % log_every == 0 or ep == 1 or ep == epochs):
                log_samples(mlflow, G, fixed, ep)
        if trial is not None:
            import optuna
            trial.report(m["val_l1"], ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
    if out_dir:
        torch.save(G.state_dict(), os.path.join(out_dir, "generator_last.pt"))
        torch.save(D.state_dict(), os.path.join(out_dir, "discriminator_last.pt"))
    return G, best


@torch.no_grad()
def log_samples(mlflow, G, fixed, ep):
    """Same fixed validation photographs each time: rows = photo | GT | generated (style of that sample)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y, s = [t.to(DEV) for t in fixed]
    G.eval(); g = G(x, s); G.train()
    k = len(x); fig, ax = plt.subplots(3, k, figsize=(1.6 * k, 5))
    for j in range(k):
        for r, im in enumerate((x[j], y[j], g[j])):
            ax[r, j].imshow(((im.permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)); ax[r, j].axis("off")
    ax[0, 0].set_title("photo", fontsize=7); ax[1, 0].set_title("target", fontsize=7); ax[2, 0].set_title("generated", fontsize=7)
    mlflow.log_figure(fig, f"samples/epoch_{ep:04d}.png"); plt.close(fig)


# ----------------------------------------------------------------------------- export
def export_onnx(G, path):
    G = G.cpu().eval()
    x, s = torch.randn(1, 3, 128, 128), torch.tensor([1])
    torch.onnx.export(G, (x, s), path, input_names=["photo", "style"], output_names=["sketch"],
                      dynamic_axes={"photo": {0: "b"}, "style": {0: "b"}, "sketch": {0: "b"}}, opset_version=17, dynamo=False)
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        xs, ss = torch.randn(4, 3, 128, 128), torch.tensor([0, 1, 2, 1])
        with torch.no_grad():
            ref = G(xs, ss).numpy()
        got = sess.run(None, {"photo": xs.numpy(), "style": ss.numpy()})[0]
        return float(np.abs(ref - got).max())
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="out")
    ap.add_argument("--trials", type=int, default=12); ap.add_argument("--trial_epochs", type=int, default=15)
    ap.add_argument("--final_epochs", type=int, default=150); ap.add_argument("--log_every", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import mlflow, optuna
    mlflow.set_tracking_uri("sqlite:///" + os.path.abspath(os.path.join(a.out, "mlflow.db")).replace("\\", "/"))
    if mlflow.get_experiment_by_name("task4_face2sketch_cgan") is None:
        mlflow.create_experiment("task4_face2sketch_cgan", artifact_location=os.path.abspath(os.path.join(a.out, "mlartifacts")))
    mlflow.set_experiment("task4_face2sketch_cgan")
    tr, va, te = load_splits(a.data)
    print(f"device={DEV} train={len(tr[0])} val={len(va[0])} test(unused)={len(te[0])} val style counts={np.bincount(va[2].numpy())}")
    fixed = tuple(t[:8] for t in va)

    def objective(trial):
        p = {
            "lr_g": trial.suggest_float("lr_g", 5e-5, 1e-3, log=True),
            "lr_d": trial.suggest_float("lr_d", 5e-5, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
            "base": trial.suggest_categorical("base", [32, 48, 64]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "emb_dim": trial.suggest_categorical("emb_dim", [8, 16, 32]),
            "lambda_l1": trial.suggest_float("lambda_l1", 10, 200, log=True),
        }
        with mlflow.start_run(run_name=f"optuna_trial_{trial.number}", nested=False):
            mlflow.log_params(p); mlflow.set_tag("stage", "optuna")
            _, best = train(p, tr, va, a.trial_epochs, mlflow=mlflow, trial=trial)
            mlflow.log_metric("best_val_l1", best["val_l1"])
        return best["val_l1"]

    study = optuna.create_study(direction="minimize", study_name="task4_cgan", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=5))
    study.optimize(objective, n_trials=a.trials)
    study.trials_dataframe().to_csv(os.path.join(a.out, "optuna_trials.csv"), index=False)
    best_p = study.best_params
    json.dump({"best_params": best_p, "best_value": study.best_value,
               "n_complete": sum(t.state.name == "COMPLETE" for t in study.trials),
               "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials)}, open(os.path.join(a.out, "optuna_best.json"), "w"), indent=2)
    print("best", best_p, study.best_value)

    with mlflow.start_run(run_name="final_training"):
        mlflow.log_params(best_p); mlflow.log_param("epochs", a.final_epochs); mlflow.set_tag("stage", "final")
        t0 = time.time()
        G, best = train(best_p, tr, va, a.final_epochs, mlflow=mlflow, log_every=a.log_every, fixed=fixed, out_dir=a.out)
        mlflow.log_metric("train_seconds", time.time() - t0)
        G.load_state_dict(torch.load(os.path.join(a.out, "generator_best.pt"), map_location=DEV))
        mlflow.log_metrics({f"best_{k}": v for k, v in best.items()})
        diff = export_onnx(G, os.path.join(a.out, "generator.onnx"))
        mlflow.log_metric("onnx_max_abs_diff", -1 if diff is None else diff)
        mlflow.log_artifact(os.path.join(a.out, "generator.onnx"))
        print("best", best, "onnx diff", diff)
    json.dump({"best_epoch_metrics": best, "onnx_max_abs_diff": diff, "params": best_p}, open(os.path.join(a.out, "final.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
