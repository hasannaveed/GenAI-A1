"""Helper Kaggle notebook: zips the out/ folder of another notebook's output (attached as input), skipping mlartifacts."""
import json, sys
out = sys.argv[1]
cells = [
    "import glob, os, zipfile\nroots = [p for p in glob.glob('/kaggle/input/**/out', recursive=True) if os.path.isdir(p)]\nprint(roots)\nassert roots, 'attach the tasks123_restoration notebook output as input'\nroot = roots[0]\nwith zipfile.ZipFile('/kaggle/working/tasks123_out.zip', 'w', zipfile.ZIP_DEFLATED) as z:\n    for dp, dn, fn in os.walk(root):\n        dn[:] = [d for d in dn if d != 'mlartifacts']\n        for f in fn:\n            p = os.path.join(dp, f); z.write(p, os.path.relpath(p, root))\nprint(os.path.getsize('/kaggle/working/tasks123_out.zip') / 1e6, 'MB')",
]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": s.splitlines(True), "outputs": [], "execution_count": None} for s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out)
