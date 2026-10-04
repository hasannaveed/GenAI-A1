"""Build a Kaggle notebook (.ipynb) that embeds src/<script>.py and runs it. Usage: make_kaggle_nb.py script.py out.ipynb 'args...'"""
import json, sys
script, out, args = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(script, encoding="utf-8").read()
name = script.replace("\\", "/").split("/")[-1]
cells = [
    ("code", "import torch\nassert torch.cuda.is_available(), 'GPU accelerator is OFF - enable GPU T4 then Save & Run All'"),
    ("code", "!pip install -q optuna mlflow onnx onnxruntime onnxscript 2>&1 | tail -2"),
    ("code", f"%%writefile {name}\n{src}"),
    ("code", f"!python {name} {args}"),
]
nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
