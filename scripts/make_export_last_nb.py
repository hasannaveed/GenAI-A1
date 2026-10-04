"""Kaggle notebook: export generator_last.pt (final epoch) of the finished Task 4 run to ONNX, with a PyTorch/ONNX parity check."""
import json, sys
out = sys.argv[1]
src = open("src/task4_gan.py", encoding="utf-8").read()
cells = [
    "!pip install -q onnx onnxruntime onnxscript 2>&1 | tail -1",
    "%%writefile task4_gan.py\n" + src,
    """import glob, json, os, torch
import task4_gan as T
root = [p for p in glob.glob('/kaggle/input/**/out', recursive=True) if os.path.isdir(p)][0]
print(root, os.listdir(root))
P = json.load(open(os.path.join(root, 'final.json')))['params']
G = T.UNetGenerator(P['base'], P['emb_dim'], P['dropout'])
G.load_state_dict(torch.load(os.path.join(root, 'generator_last.pt'), map_location='cpu'))
diff = T.export_onnx(G, '/kaggle/working/generator_last.onnx')
print('onnx max abs diff', diff, os.path.getsize('/kaggle/working/generator_last.onnx') / 1e6, 'MB')""",
]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": s.splitlines(True), "outputs": [], "execution_count": None} for s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out)
