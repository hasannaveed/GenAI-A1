"""Extra report evidence required by the rubric: dataset samples + counts, corruption gallery (every type x severity),
FS2K sample pairs, Task-4 Optuna plot, parameter counts of every model, split-overlap check.
    python scripts/make_report_extras.py
"""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "src")
import common as C  # noqa: E402
import task4_gan as T4  # noqa: E402

FIG = "report/figs"
TAB = "report/tables"

# ------------------------------------------------------------------ split / overlap check
tv, tr, va, te = C.load_pets("data/pets_128.npz")
split = json.load(open("results/tasks123/manifests/split_seed42.json"))
assert split["train"] == [int(i) for i in tr] and split["val"] == [int(i) for i in va], "stored split != regenerated split"
chk = {"trainval_images": len(tv), "train": len(tr), "val": len(va), "test": len(te),
       "train_val_overlap": len(set(map(int, tr)) & set(map(int, va))),
       "train_plus_val_equals_trainval": len(set(map(int, tr)) | set(map(int, va))) == len(tv),
       "seed": 42, "split_regenerates_identically": True}
d = np.load("data/pets_128.npz"); names_tv, names_te = d["names_trainval"], d["names_test"]
chk["trainval_test_name_overlap"] = len(set(names_tv.tolist()) & set(names_te.tolist()))
fs = np.load("data/fs2k_128.npz")
tr4, va4 = T4.load_splits("data/fs2k_128.npz")[:2]
chk["fs2k"] = {"official_train": int(len(fs["style_train"])), "train": int(len(tr4[0])), "val": int(len(va4[0])), "official_test": int(len(fs["style_test"])),
               "val_style_counts": np.bincount(va4[2].numpy()).tolist(), "train_style_counts": np.bincount(tr4[2].numpy()).tolist(),
               "test_style_counts": np.bincount(fs["style_test"]).tolist()}
json.dump(chk, open("results/split_check.json", "w"), indent=2)
print(json.dumps(chk, indent=1))

# ------------------------------------------------------------------ dataset samples (Oxford + FS2K)
rng = np.random.RandomState(3)
idx = rng.choice(len(tv), 10, replace=False)
fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.1))
for a, i in zip(ax.ravel(), idx):
    a.imshow(tv[i].permute(1, 2, 0).numpy()); a.axis("off")
fig.suptitle(f"Oxford-IIIT Pet, 128x128 RGB: trainval {len(tv)} (train {len(tr)} / val {len(va)}), official test {len(te)}", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/dataset_pets.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.2))
for s in range(3):
    ii = np.where(fs["style_train"] == s)[0][:2]
    for j, i in enumerate(ii):
        ax[s, 2 * j].imshow(fs["photo_train"][i]); ax[s, 2 * j + 1].imshow(fs["sketch_train"][i])
        ax[s, 2 * j].set_title(f"style {s+1}: photo", fontsize=7); ax[s, 2 * j + 1].set_title("paired sketch", fontsize=7)
for a in ax.ravel(): a.axis("off")
fig.suptitle(f"FS2K pairs 128x128: official train {chk['fs2k']['official_train']} (train {chk['fs2k']['train']} / val {chk['fs2k']['val']}), test {chk['fs2k']['official_test']}", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/dataset_fs2k.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ corruption gallery from the stored TEST manifest
man = json.load(open("results/tasks123/manifests/test_manifest.json"))
rows = [5, 40]  # two test images
titles = ["clean", "S&P p=.03", "S&P p=.08", "S&P p=.15", "blur 3/.7", "blur 5/1.5", "blur 7/2.5", "occ 1 (10%)", "occ 2 (20%)", "occ 3 (35%)"]
fig, ax = plt.subplots(len(rows), 10, figsize=(7.2, 1.55 * len(rows) + 0.3))
for r, im in enumerate(rows):
    for c in range(10):
        m = man[im * 10 + c]
        assert m["img"] == im
        clean = te[im].float() / 255
        out = C.apply_spec(clean, m["spec"])
        ax[r, c].imshow(out.permute(1, 2, 0).clamp(0, 1).numpy()); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(titles[c], fontsize=5.5)
plt.tight_layout(); plt.savefig(f"{FIG}/corruption_gallery.png", dpi=170); plt.close(fig)

# ------------------------------------------------------------------ Task-4 Optuna history (from the stored trials CSV)
rows4 = list(csv.DictReader(open("results/task4/optuna_trials.csv")))
fig, ax = plt.subplots(figsize=(3.4, 2.4))
xs = [int(r["number"]) for r in rows4]; ys = [float(r["value"]) for r in rows4]
done = [r["state"] == "COMPLETE" for r in rows4]
ax.scatter([x for x, d in zip(xs, done) if d], [y for y, d in zip(ys, done) if d], c="C0", label="complete")
ax.scatter([x for x, d in zip(xs, done) if not d], [y for y, d in zip(ys, done) if not d], c="C3", marker="x", label="pruned (last val L1)")
best = np.minimum.accumulate([y if d else np.inf for y, d in zip(ys, done)]); ax.plot(xs, best, "C1-", label="best so far")
ax.set_xlabel("trial"); ax.set_ylabel("val L1 ([-1,1])"); ax.legend(fontsize=6); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/optuna_task4_history.png", dpi=170); plt.close(fig)

# ------------------------------------------------------------------ parameter counts for every trained model
cnt = lambda m: sum(p.numel() for p in m.parameters())
dae = lambda f: (lambda d: C.DAE(d["p"]["base"], d["p"]["latent"], d["p"].get("dropout", 0.1)))(torch.load(f, map_location="cpu"))
t1a, t1b = dae("results/tasks123/ckpt/task1_dae.pt"), dae("results/task1_v2/ckpt/task1_dae_v2.pt")
sp = dae("results/tasks123/ckpt/task2_expert_blur.pt")
dc = torch.load("results/tasks123/ckpt/task2_classifier.pt", map_location="cpu")["p"]
clf = C.Classifier(dc["base"], dc["dropout"], dc["blocks"])
g = json.load(open("results/task4/final.json"))["params"]
G, D = T4.UNetGenerator(g["base"], g["emb_dim"], g["dropout"]), T4.PatchDiscriminator(g["base"], g["emb_dim"])
latent = lambda m, k: k * 64
rows = [
    ("Task 1 DAE, run A (deployed: no)", cnt(t1a), "K=8: 512-value latent", "AdamW, cosine, 40 ep, bs 16"),
    ("Task 1 DAE, run B (deployed)", cnt(t1b), "K=16: 1,024-value latent", "AdamW, cosine, 60 ep, bs 16"),
    ("Task 2 classifier", cnt(clf), "4 logits", "AdamW, cosine, 20 ep, bs 16"),
    ("Task 2 specialist (each of 3)", cnt(sp), "K=64: 4,096-value latent", "AdamW, cosine, 40 ep, bs 16"),
    ("Task 3 soft MoE (gate + 3 experts)", cnt(clf) + 3 * cnt(sp), "4 weights, tau=0.60", "AdamW, 3 warm-up + 20 joint ep, bs 32"),
    ("Task 4 generator", cnt(G), "6 down / 5 up + skips, style emb. 32", "Adam b1=.5, 150 ep, bs 32"),
    ("Task 4 discriminator (training only)", cnt(D), "14x14 patch logits", "Adam b1=.5, 150 ep, bs 32"),
]
L = [r"\begin{tabular}{lrll}", r"\toprule", r"Model & Parameters & Bottleneck / output & Training \\", r"\midrule"]
for n, p, b, t in rows:
    L.append(f"{n} & {p:,} & {b} & {t} \\\\".replace("&", "&", 1).replace("_", r"\_"))
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{TAB}/params.tex", "w").write("\n".join(L).replace("%", r"\%") + "\n")
json.dump({n: p for n, p, _, _ in rows}, open("results/param_counts.json", "w"), indent=2)
for n, p, _, _ in rows: print(f"{p:>12,}  {n}")
