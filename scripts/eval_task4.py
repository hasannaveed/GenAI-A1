"""Task 4 test evaluation + figures, using the exported ONNX generator and the official FS2K test split.
    python scripts/eval_task4.py data/fs2k_128.npz models/generator.onnx results/task4 report/figs
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, "src")
from common import ssim  # noqa: E402

npz, onnx_path, res_dir, fig_dir = sys.argv[1:5]
TAG = sys.argv[5] if len(sys.argv) > 5 else ""  # e.g. "_last" for the final-epoch checkpoint
d = np.load(npz)
photo, sketch, style = d["photo_test"], d["sketch_test"], d["style_test"]
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
to_in = lambda a: (a.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1.0)
to_img = lambda a: ((a.transpose(0, 2, 3, 1) + 1) / 2).clip(0, 1)


def gen(x, s):
    return np.concatenate([sess.run(None, {"photo": to_in(x[i:i + 64]), "style": s[i:i + 64].astype(np.int64)})[0] for i in range(0, len(x), 64)])


# own-style generation
out = gen(photo, style)
g01 = torch.from_numpy((out + 1) / 2); t01 = torch.from_numpy(sketch.transpose(0, 3, 1, 2).astype(np.float32) / 255)
l1 = (g01 - t01).abs().mean((1, 2, 3)).numpy()
mse = ((g01 - t01) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
psnr = (-10 * torch.log10(mse)).numpy()
ss = ssim(g01, t01, per_sample=True).numpy()
rows = []
for name, m in [("all", np.ones(len(style), bool))] + [(f"style {k+1}", style == k) for k in range(3)]:
    rows.append({"subset": name, "n": int(m.sum()), "l1": float(l1[m].mean()), "ssim": float(ss[m].mean()), "psnr": float(psnr[m].mean())})
# does the style condition matter? generate every test photo with each style and measure mean difference between styles
alt = [gen(photo, np.full(len(photo), k)) for k in range(3)]
style_diff = {f"{a+1}vs{b+1}": float(np.abs(alt[a] - alt[b]).mean() / 2) for a in range(3) for b in range(a + 1, 3)}
json.dump({"test_results": rows, "mean_abs_diff_between_styles_[0,1]": style_diff, "note": "official FS2K test split, never used for training/selection"},
          open(f"{res_dir}/task4_test_results{TAG}.json", "w"), indent=2)
print(json.dumps(rows, indent=1)); print(style_diff)

# LaTeX table
L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Test subset & $n$ & L1 & SSIM & PSNR (dB) \\", r"\midrule"]
for r in rows: L.append(f"{r['subset']} & {r['n']} & {r['l1']:.4f} & {r['ssim']:.4f} & {r['psnr']:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"report/tables/task4_test{TAG}.tex", "w").write("\n".join(L) + "\n")

# figure 1: style comparison for 2 photos of each style
rng = np.random.RandomState(0)
pick = np.concatenate([rng.choice(np.where(style == k)[0], 2, replace=False) for k in range(3)])
fig, ax = plt.subplots(len(pick), 5, figsize=(7.2, 1.45 * len(pick)))
cols = ["photo", "ground truth", "G, style 1", "G, style 2", "G, style 3"]
for r, i in enumerate(pick):
    ims = [photo[i] / 255, sketch[i] / 255] + [to_img(alt[k][i:i + 1])[0] for k in range(3)]
    for c, im in enumerate(ims):
        ax[r, c].imshow(im); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(cols[c], fontsize=7)
    ax[r, 1].text(2, 12, f"true style {style[i]+1}", fontsize=6, color="red", backgroundcolor="white")
plt.tight_layout(); plt.savefig(f"{fig_dir}/task4_styles{TAG}.png", dpi=150); plt.close(fig)

# figure 2: four worst test cases (highest L1) and 4 best
for tag, idx in (("failures", np.argsort(-l1)[:4]), ("best", np.argsort(l1)[:4])):
    fig, ax = plt.subplots(len(idx), 3, figsize=(5, 1.6 * len(idx)))
    for r, i in enumerate(idx):
        for c, (im, t) in enumerate(((photo[i] / 255, "photo"), (sketch[i] / 255, "ground truth"), (to_img(out[i:i + 1])[0], f"generated (style {style[i]+1})"))):
            ax[r, c].imshow(im); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(t, fontsize=7)
        ax[r, 0].text(2, 12, f"L1 {l1[i]:.3f}  SSIM {ss[i]:.2f}", fontsize=6, color="yellow", backgroundcolor="black")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/task4_{tag}{TAG}.png", dpi=150); plt.close(fig)
print("figures written")
