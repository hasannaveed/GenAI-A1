"""Helper Kaggle notebook: zips a folder from another notebook's output (attached as input).
Usage: make_bundle_nb.py out.ipynb <folder name> <zip name> [exclude_ext,...]  e.g.  ... bundle_task4.ipynb out task4_out.zip .pt"""
import json, sys
out, folder, zipname = sys.argv[1], sys.argv[2], sys.argv[3]
excl = sys.argv[4].split(",") if len(sys.argv) > 4 else []
code = f"""import glob, os, zipfile
roots = [p for p in glob.glob('/kaggle/input/**/{folder}', recursive=True) if os.path.isdir(p)]
print(roots)
assert roots, 'attach the notebook output as input'
root = roots[0]
EXCL_EXT = {excl!r}
with zipfile.ZipFile('/kaggle/working/{zipname}', 'w', zipfile.ZIP_DEFLATED) as z:
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f); rel = os.path.relpath(p, root)
            if any(f.endswith(e) for e in EXCL_EXT): continue
            if 'mlartifacts' in rel and f.endswith('.onnx'): continue   # duplicate of the exported model
            z.write(p, rel)
print(os.path.getsize('/kaggle/working/{zipname}') / 1e6, 'MB')
"""
nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": code.splitlines(True), "outputs": [], "execution_count": None}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out)
