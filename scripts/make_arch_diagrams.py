"""Draw the architecture diagrams used in the report. Usage: python scripts/make_arch_diagrams.py report/figs"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = sys.argv[1]
C = {"io": "#dbe4ff", "enc": "#ffd8a8", "lat": "#ffa8a8", "dec": "#b2f2bb", "gate": "#d0bfff", "id": "#e9ecef", "gan": "#99e9f2"}


def box(ax, x, y, w, h, text, color, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def arrow(ax, p, q, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color="#333"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax


# ---------------------------------------------------------------- Task 1
fig, ax = canvas(7.2, 1.9)
items = [("corrupted\n$\\tilde{x}$\n3x128x128", "io"), ("conv s2 x4\n(b,2b,4b,8b)\nBN+ReLU", "enc"), ("1x1 conv\nlatent K x 8x8\n+ Dropout2d", "lat"),
         ("1x1 conv\n+BN+ReLU\n(8b)", "dec"), ("ConvT x4\n(4b,2b,b,b)\nBN+ReLU", "dec"), ("conv3x3\n+ sigmoid\n$\\hat{x}$", "io")]
x = 0.1
for i, (t, c) in enumerate(items):
    box(ax, x, 0.55, 1.0, 0.85, t, C[c]);
    if i: arrow(ax, (x - 0.15, 0.97), (x, 0.97))
    x += 1.18
ax.text(3.6, 0.15, "No skip connections: all information passes through the K-channel 8x8 bottleneck", ha="center", fontsize=7, style="italic")
plt.savefig(f"{OUT}/arch_task1.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Task 2
fig, ax = canvas(7.2, 3.2)
box(ax, 0.1, 1.3, 1.0, 0.7, "input $\\tilde{x}$", C["io"])
box(ax, 1.5, 1.3, 1.5, 0.7, "CNN classifier $C$\n4 conv blocks + GAP\n$p=\\mathrm{softmax}$", C["gate"])
box(ax, 3.4, 1.3, 1.0, 0.7, "$r=\\arg\\max p$", C["id"])
arrow(ax, (1.1, 1.65), (1.5, 1.65)); arrow(ax, (3.0, 1.65), (3.4, 1.65))
rows = [("clean: identity bypass", 2.55, "id"), ("$A_{salt}$ (DAE)", 1.7, "dec"), ("$A_{blur}$ (DAE)", 0.85, "dec"), ("$A_{occ}$ (DAE)", 0.0, "dec")]
for t, y, c in rows:
    box(ax, 4.9, y + 0.05, 1.5, 0.6, t, C[c]); arrow(ax, (4.4, 1.65), (4.9, y + 0.35))
box(ax, 6.65, 1.3, 0.5, 0.7, "$\\hat{x}$", C["io"])
for t, y, c in rows:
    arrow(ax, (6.4, y + 0.35), (6.65, 1.65))
ax.text(0.1, 0.35, "Specialists: same architecture as Task 1, independent parameters,\ntrained only on their own corruption.", fontsize=7, style="italic")
plt.savefig(f"{OUT}/arch_task2.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Task 3
fig, ax = canvas(7.2, 3.2)
box(ax, 0.1, 1.3, 1.0, 0.7, "input $\\tilde{x}$", C["io"])
box(ax, 1.5, 2.2, 1.8, 0.7, "gate $G$ (init. from $C$)\n$w=\\mathrm{softmax}(G/\\tau)$", C["gate"])
arrow(ax, (1.1, 1.75), (1.5, 2.55))
rows = [("identity", 1.75, "id"), ("$A_{salt}$ (init. specialist)", 1.05, "dec"), ("$A_{blur}$ (init. specialist)", 0.35, "dec"), ("$A_{occ}$ (init. specialist)", -0.35, "dec")]
for i, (t, y, c) in enumerate(rows):
    box(ax, 3.7, y, 1.9, 0.55, t, C[c]); arrow(ax, (1.1, 1.65), (3.7, y + 0.27))
    ax.text(5.7, y + 0.18, f"$\\times w_{i+1}$", fontsize=8)
box(ax, 6.4, 1.0, 0.8, 0.7, "$\\sum \\Rightarrow\\hat{x}$", C["io"])
arrow(ax, (3.3, 2.55), (6.8, 1.7)); ax.text(5.0, 2.45, "weights $w_1..w_4$ (softmax)", fontsize=7, style="italic")
for t, y, c in rows: arrow(ax, (6.0, y + 0.27), (6.4, 1.35))
ax.set_ylim(-0.6, 3.2)
plt.savefig(f"{OUT}/arch_task3.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Task 4
fig, ax = canvas(7.2, 3.3); ax.set_ylim(-0.3, 3.3)
box(ax, 0.1, 1.8, 0.9, 0.7, "photo $x$\n3x128x128", C["io"])
box(ax, 0.1, 0.7, 0.9, 0.7, "style $s\\in\\{1,2,3\\}$\nembedding $E$", C["gate"])
box(ax, 1.4, 1.4, 1.1, 0.8, "tile $E$ + concat\n(input map)", C["id"])
box(ax, 2.8, 1.4, 1.4, 0.8, "U-Net encoder\n6 x conv s2", C["enc"])
box(ax, 4.5, 1.4, 1.3, 0.8, "2x2 bottleneck\n+ concat $E$", C["lat"])
box(ax, 6.0, 1.4, 1.2, 0.8, "U-Net decoder\n(skips) + tanh", C["dec"])
arrow(ax, (1.0, 2.15), (1.4, 1.95)); arrow(ax, (1.0, 1.05), (1.4, 1.65)); arrow(ax, (2.5, 1.8), (2.8, 1.8)); arrow(ax, (4.2, 1.8), (4.5, 1.8)); arrow(ax, (5.8, 1.8), (6.0, 1.8))
ax.text(3.6, 2.45, "Generator $G(x,s)\\rightarrow\\hat{y}$", fontsize=8, ha="center", weight="bold")
box(ax, 0.1, -0.15, 4.4, 0.75, "PatchGAN $D(x,y,s)$: concat(photo, sketch, tiled $E$)\n-> 3 x conv s2 -> 2 x conv -> 14x14 patch logits", C["gan"], fs=6.5)
box(ax, 4.8, -0.15, 2.4, 0.75, "G loss: BCE-logits adv.\n+ $\\lambda_{L1}\\cdot$L1($y,\\hat{y}$)", C["id"], fs=6.5)
plt.savefig(f"{OUT}/arch_task4.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Application
fig, ax = canvas(7.2, 2.0)
b = [("Browser\nReact + Tailwind\n(4 workspaces)", "io"), ("nginx\n(static + /api proxy)\n:8080", "id"), ("FastAPI\nvalidate - preprocess -\ncorrupt - route", "gate"), ("onnxruntime\n7 ONNX models\n(/models volume)", "dec")]
x = 0.1
for i, (t, c) in enumerate(b):
    box(ax, x, 0.5, 1.5, 1.0, t, C[c]);
    if i: arrow(ax, (x - 0.25, 1.0), (x, 1.0), "<|-|>")
    x += 1.8
ax.text(3.6, 0.1, "docker compose up --build  (frontend + backend containers)", ha="center", fontsize=7, style="italic")
plt.savefig(f"{OUT}/arch_app.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("diagrams written to", OUT)
