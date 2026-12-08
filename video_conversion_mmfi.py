"""

Código adicional para converter frames de formato .png para arquivos .npy
Feito por meio de ferramenta Claude

Convert MM-Fi depth frame folders into one array file per sequence.

Expected layout (edit LEVELS if your folder order differs):
    ROOT/<level0>/<level1>/<level2>/depth/*.png

Each sequence produces a file saved NEXT TO its depth folder, inside the action folder:
    ROOT/<level0>/<level1>/<level2>/<volunteer>_<scene>_<action>_depth<NUM_FRAMES>.npy
        depth, uint16 [NUM_FRAMES, H, W] (millimeters)
and one row per sequence in INDEX_PATH with the volunteer, scene and action.


-----> isso foi feito para mudar pouca coisa no dataloader original do MMFi


With FORMAT = "npz" the metadata is stored inside the file instead:
    depth, volunteer, scene, action, frame_ids
"""

import os
import re
import csv
import glob
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

# ----------------------------- settings -----------------------------
ROOT = "/path/to/dataset"
INDEX_PATH = os.path.join(ROOT, "mmfi_depth_index.csv")   # list of all saved files + metadata

# Folder names from ROOT down to the depth folder, in order.
# Check one real path first: the official MM-Fi layout is E01/S01/A01
# (environment/subject/action). Put the names in the order YOUR folders use.
LEVELS = ("volunteer", "scene", "action")
DEPTH_DIR = "depth"

# This one is set at 60 but can be cut inside the main code
NUM_FRAMES = 60            # frames saved per sequence
SAMPLING = "first"       # "uniform": spread across the whole sequence, "first": first N frames
SIZE = (256, 212)                # None = keep native resolution, or (W, H) to resize (nearest-neighbor)
FORMAT = "npy"             # "npy" (fast, memory-mappable) or "npz" (metadata stored inside the file)
WORKERS = 8

# Optional filters. None = keep everything.
FILTERS = {
    "volunteer": None,                      # e.g. ["S01", "S02"]
    "scene": None,                          # e.g. ["E01"]
    "action": None,                         # e.g. ["A12", "A13", "A14", "A17", "A19", "A20", "A26", "A27"]
}
# --------------------------------------------------------------------


def frame_number(path):
    nums = re.findall(r"\d+", os.path.basename(path))
    return int(nums[-1]) if nums else -1


def pick_indices(total):
    if SAMPLING == "first":
        return np.arange(min(NUM_FRAMES, total))
    # uniform; if the sequence is shorter than NUM_FRAMES, some frames repeat
    return np.linspace(0, total - 1, NUM_FRAMES).round().astype(int)


def load_depth(path):
    im = Image.open(path)
    if SIZE is not None:
        im = im.resize(SIZE, Image.NEAREST)   # nearest: no invented depth values at edges
    return np.asarray(im).astype(np.uint16)


def process(depth_dir):
    seq_dir = os.path.dirname(depth_dir)
    parts = os.path.relpath(seq_dir, ROOT).split(os.sep)
    meta = dict(zip(LEVELS, parts))

    for key, allowed in FILTERS.items():
        if allowed is not None and meta[key] not in allowed:
            return None

    name = "_".join(meta[k] for k in LEVELS)
    ext = "npz" if FORMAT == "npz" else "npy"
    out = os.path.join(seq_dir, f"{name}_depth{NUM_FRAMES}.{ext}")   # saved in the action folder

    files = sorted(glob.glob(os.path.join(depth_dir, "*.png")), key=frame_number)
    if not files:
        print(f"[skip] {name}: no png files in {depth_dir}")
        return None

    idx = pick_indices(len(files))
    row = {"path": out, **meta, "n_source_frames": len(files), "n_saved_frames": len(idx)}
    if len(files) < NUM_FRAMES and SAMPLING == "uniform":
        print(f"[warn] {name}: only {len(files)} frames, some will repeat")

    if os.path.exists(out):                      # already converted, skip
        return row

    clip = np.stack([load_depth(files[i]) for i in idx])          # [T, H, W] uint16

    # write to a temp file first, then rename, so an interrupted run never leaves a half-written file
    tmp = os.path.join(seq_dir, f"{name}.tmp.{ext}")
    if FORMAT == "npz":
        np.savez(tmp, depth=clip,
                 frame_ids=np.array([frame_number(files[i]) for i in idx]),
                 **{k: np.array(v) for k, v in meta.items()})
    else:
        np.save(tmp, clip)
    os.replace(tmp, out)
    return row


def main():
    pattern = os.path.join(ROOT, *["*"] * len(LEVELS), DEPTH_DIR)
    depth_dirs = sorted(glob.glob(pattern))
    print(f"found {len(depth_dirs)} sequences matching {pattern}")
    if not depth_dirs:
        print("nothing found: check ROOT, LEVELS and DEPTH_DIR against a real path")
        return

    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        rows = [r for r in ex.map(process, depth_dirs) if r is not None]

    index = INDEX_PATH
    cols = ["path", *LEVELS, "n_source_frames", "n_saved_frames"]
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} sequences -> {index}")


if __name__ == "__main__":
    main()