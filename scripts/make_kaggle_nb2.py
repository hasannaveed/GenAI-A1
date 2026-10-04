"""Build the Tasks 1-3 Kaggle notebook: embeds src/common.py + src/restoration_pipeline.py, downloads Oxford-IIIT Pet, runs pipeline."""
import json, sys
out = sys.argv[1]
common = open("src/common.py", encoding="utf-8").read()
pipe = open("src/restoration_pipeline.py", encoding="utf-8").read()
cells = [
    "import torch\nassert torch.cuda.is_available(), 'GPU accelerator is OFF - enable GPU T4 then Save & Run All'",
    "!pip install -q optuna mlflow onnx onnxruntime onnxscript 2>&1 | tail -2",
    "%%writefile common.py\n" + common,
    "%%writefile restoration_pipeline.py\n" + pipe,
    "from common import prepare_pets\nprepare_pets('/kaggle/working/pets_raw', '/kaggle/working/pets_128.npz', download=True)",
    "!python restoration_pipeline.py --pets /kaggle/working/pets_128.npz --out /kaggle/working/out --budget std --stages t1,t2cls,t2spec,t3",
]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": s.splitlines(True), "outputs": [], "execution_count": None} for s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out)
