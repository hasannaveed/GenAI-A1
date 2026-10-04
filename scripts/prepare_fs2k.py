"""Pack FS2K photo/sketch pairs into one 128x128 npz (official train/test kept separate).

Output arrays: photo_{train,test} uint8 [N,128,128,3], sketch_{train,test} uint8 [N,128,128,3],
style_{train,test} int64 [N] (0,1,2 from the official `style` annotation), names_*.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/FS2K/FS2K")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/fs2k_128.npz")
S = 128
arrays = {}
for split in ("train", "test"):
    ann = json.load(open(root / f"anno_{split}.json"))
    photos, sketches, styles, names = [], [], [], []
    for a in ann:
        folder, stem = a["image_name"].split("/")  # photo1/image0110
        k = folder.replace("photo", "")
        photo_p = root / "photo" / folder / f"{stem}.jpg"
        sk_dir = root / "sketch" / f"sketch{k}"
        sk_stem = stem.replace("image", "sketch")
        cands = [p for p in (sk_dir / f"{sk_stem}.jpg", sk_dir / f"{sk_stem}.png") if p.exists()]
        assert photo_p.exists() and len(cands) == 1, (photo_p, sk_dir, sk_stem)
        sketch_p = cands[0]
        # NOTE: the official `style` annotation is the condition label; it does NOT equal the folder index.
        photos.append(np.asarray(Image.open(photo_p).convert("RGB").resize((S, S), Image.BICUBIC)))
        sketches.append(np.asarray(Image.open(sketch_p).convert("RGB").resize((S, S), Image.BICUBIC)))
        styles.append(a["style"])
        names.append(a["image_name"])
    arrays[f"photo_{split}"] = np.stack(photos)
    arrays[f"sketch_{split}"] = np.stack(sketches)
    arrays[f"style_{split}"] = np.array(styles, dtype=np.int64)
    arrays[f"names_{split}"] = np.array(names)
    print(split, len(styles), np.bincount(styles))
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, **arrays)
print("saved", out, f"{out.stat().st_size/1e6:.1f} MB")
