"""Independent check that images in the report are genuine model outputs.
Re-runs the deployed ONNX models on the stored test manifest / validation photos and compares with report figures."""
import json
import sys

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, "src")
import common as C  # noqa: E402

cpu = ["CPUExecutionProvider"]
print("=" * 78)
print("A. Task 1 (run B) failure cases: recompute PSNR with models/universal_dae.onnx (printed on the figure)")
tv, tr, va, te = C.load_pets("data/pets_128.npz")
man = json.load(open("results/tasks123/manifests/test_manifest.json"))
meta = json.load(open("results/task1_v2/results/task1_meta_v2.json"))
s1 = ort.InferenceSession("models/universal_dae.onnx", providers=cpu)
for i in meta["failures"]:
    m = man[i]
    clean = te[m["img"]].float() / 255
    x = C.apply_spec(clean, m["spec"])
    out = s1.run(None, {"image": x[None].numpy()})[0][0]
    out = np.clip(out, 0, 1)
    mse = float(((out - clean.numpy()) ** 2).mean())
    print(f"   manifest row {i:6d}  {C.COND[m['cond']]}/{C.LEVEL_NAMES[m['level']]:6s}  image #{m['img']:4d}  recomputed PSNR = {-10*np.log10(mse):5.2f} dB")
print("   (figure titles read 9.4, 9.8, 10.4, 14.7 dB for the four rows)")

print("=" * 78)
print("B. Task 3 gate weights for the 'one expert dominates' examples, recomputed with models/soft_moe.onnx")
a = json.load(open("results/tasks123/results/task3_routing_analysis.json"))
s3 = ort.InferenceSession("models/soft_moe.onnx", providers=cpu)
for i in a["dominant_rows"]:
    m = man[i]
    clean = te[m["img"]].float() / 255
    x = C.apply_spec(clean, m["spec"])
    out, w = s3.run(None, {"image": x[None].numpy()})
    print(f"   manifest row {i:6d}  {C.COND[m['cond']]:12s}/{C.LEVEL_NAMES[m['level']]:6s}  w = [identity, salt, blur, occ] = {np.round(w[0], 2).tolist()}")

print("=" * 78)
print("C. Task 4 figures: regenerate from models/generator.onnx + the official FS2K test split, compare pixels with report/figs")
import subprocess, shutil, os
os.makedirs("data/verify", exist_ok=True)
for f in ("task4_styles_last.png", "task4_failures_last.png"):
    shutil.copy(f"report/figs/{f}", f"data/verify/orig_{f}")
subprocess.run([sys.executable, "scripts/eval_task4.py", "data/fs2k_128.npz", "models/generator.onnx", "data/verify", "data/verify", "_last"], check=True, capture_output=True)
for f in ("task4_styles_last.png", "task4_failures_last.png"):
    a_ = np.asarray(Image.open(f"data/verify/orig_{f}").convert("RGB")).astype(int)
    b_ = np.asarray(Image.open(f"data/verify/{f}").convert("RGB")).astype(int)
    same = a_.shape == b_.shape
    print(f"   {f:28s} same size: {same}  identical pixels: {100*(a_==b_).mean():.2f} %  max abs diff: {np.abs(a_-b_).max() if same else 'n/a'}")
shutil.copy("data/verify/task4_test_results_last.json", "data/verify/_t.json") if os.path.exists("data/verify/task4_test_results_last.json") else None

print("=" * 78)
print("D. Task 4 training-time sample grid (epoch 150): regenerate the 'generated' row with models/generator.onnx on the same 8 validation photos")
import task4_gan as T4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
tr4, va4, _ = T4.load_splits("data/fs2k_128.npz")
x, y, s = [t[:8] for t in va4]
g = ort.InferenceSession("models/generator.onnx", providers=cpu).run(None, {"photo": x.numpy(), "style": s.numpy().astype(np.int64)})[0]
fig, ax = plt.subplots(3, 8, figsize=(1.6 * 8, 5))
for j in range(8):
    for r, im in enumerate((torch.from_numpy(x[j].numpy()), y[j], torch.from_numpy(g[j]))):
        ax[r, j].imshow(((im.permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)); ax[r, j].axis("off")
ax[0, 0].set_title("photo", fontsize=7); ax[1, 0].set_title("target", fontsize=7); ax[2, 0].set_title("generated", fontsize=7)
fig.savefig("data/verify/regen_ep150.png"); plt.close(fig)
orig = np.asarray(Image.open("report/figs/task4_samples_ep150.png").convert("RGB")).astype(int)
new = np.asarray(Image.open("data/verify/regen_ep150.png").convert("RGB")).astype(int)
if orig.shape == new.shape:
    d = np.abs(orig - new)
    print(f"   same size; identical pixels {100*(d==0).mean():.2f} %; pixels differing by >8/255: {100*(d>8).mean():.3f} %; mean abs diff {d.mean():.3f}")
else:
    print("   size differs", orig.shape, new.shape)
print("   control: a DIFFERENT checkpoint (epoch-19 model) should NOT reproduce it:")
if os.path.exists("results/task4/generator_best_l1.onnx"):
    g2 = ort.InferenceSession("results/task4/generator_best_l1.onnx", providers=cpu).run(None, {"photo": x.numpy(), "style": s.numpy().astype(np.int64)})[0]
    print(f"   mean |epoch150 - epoch19| output difference = {np.abs(g - g2).mean():.4f} (in [-1,1] units)  vs  |epoch150 - ONNX-regenerated epoch150| = 0 by construction")
