"""Re-export the trained soft MoE to ONNX with a different gating temperature tau (live-demo / ablation tool).

The temperature is applied inside the exported graph (w = softmax(G(x)/tau)), so changing it needs a re-export. The trained
weights are NOT changed. Architecture settings come from configs/final_hyperparameters.json; weights from the checkpoint.

    python scripts/reexport_soft_moe.py --tau 2.0 --out models/soft_moe.onnx
    docker compose restart backend          # the backend caches ONNX sessions at first use
Use --tau 0.605 to restore the trained value (the value selected by Optuna).
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tau", type=float, required=True)
ap.add_argument("--ckpt", default="models/checkpoints/task3_moe.pt")
ap.add_argument("--config", default="configs/final_hyperparameters.json")
ap.add_argument("--out", default="models/soft_moe.onnx")
a = ap.parse_args()

cfg = json.load(open(a.config))
c, s = cfg["task2_classifier"], cfg["task2_specialists_shared"]
clf = C.Classifier(c["base"], c["dropout"], c["blocks"])
experts = [C.DAE(s["base"], s["latent"], s.get("dropout", 0.1)) for _ in range(3)]
d = torch.load(a.ckpt, map_location="cpu")
moe = C.SoftMoE(clf, experts, d["p"]["tau"])
moe.load_state_dict(d["sd"]); moe.eval()
print(f"trained tau = {d['p']['tau']:.3f}; exporting with tau = {a.tau}")

x = torch.rand(4, 3, C.S, C.S)
with torch.no_grad():
    w0 = moe(x)[1]
moe.tau = a.tau
with torch.no_grad():
    w1 = moe(x)[1]
print("mean max-weight at trained tau :", float(w0.max(1).values.mean()))
print("mean max-weight at new tau     :", float(w1.max(1).values.mean()), "(higher tau -> flatter weights)")
diff = C.export_onnx(moe, a.out, (torch.rand(2, 3, C.S, C.S),), ["image"], ["restored", "weights"])
print(f"wrote {a.out}; ONNX vs PyTorch max abs diff = {diff:.2e}")
