
'''

Código adicional feito a partir de ferramenta de IA para converter vídeos do dataset PMU-MMD
em arquivos em formato .npy

O dataset se organiza em quatro pastas
- data-L-depth  -> Visao esquerda
- data-R-depth  -> Visao direita
- data-M-depth  -> Visao frontal 
- label -> anotações


Cada arquivo de labels possui N linhas com os dados
label, inicio, fim, confiança
label = atividade (1 a 51)
inicio = frame onde inicia a atividade
fim = frame de fim da atividade
confianca = 1 ou 2 (ignorar)

'''


import os, re, glob, csv
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

LABEL_DIR  = "/path/to/label"      # the .txt files
FRAME_DIR  = "/path/to/root/pmu"           # one folder per video, same name as its .txt
DST        = "/home/alex/pmu/npy"
MODALITY   = "depth"                  # "rgb" or "depth"
SIZE       = (256, 212)             # (W, H)
NUM_FRAMES = 30                     # frames sampled uniformly per segment
SELECTED   = None # original label IDs to keep; None = keep all
WORKERS    = 8


def frame_id(path):
    return int(re.findall(r"\d+", os.path.basename(path))[-1])


def load_frame(path):
    im = Image.open(path)
    if MODALITY == "rgb":
        return np.asarray(im.convert("RGB").resize(SIZE, Image.BILINEAR), dtype=np.uint8)
    # depth: keep raw 16-bit values, nearest-neighbor so no fake depths appear at edges
    return np.asarray(im.resize(SIZE, Image.NEAREST)).astype(np.uint16)


def process_video(label_path):
    name = os.path.splitext(os.path.basename(label_path))[0]
    if name[-1] == "L":
        folder_path = os.path.join(FRAME_DIR, "data-L-depth/")
    if name[-1] == "M":
        folder_path = os.path.join(FRAME_DIR, "data-M-depth/")
    if name[-1] == "R":
        folder_path = os.path.join(FRAME_DIR, "data-R-depth/")

    folder = os.path.join(folder_path, name+"/depth/")
    if not os.path.isdir(folder):
        print(f"[skip] no frame folder for {name}")
        return []

    # map frame number -> file, so label frame numbers work whether files start at 0 or 1
    files = {frame_id(p): p for p in glob.glob(os.path.join(folder, "*.png"))}
    out_dir = os.path.join(DST, MODALITY)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    with open(label_path) as f:
        for n, line in enumerate(f):
            parts = [p for p in re.split(r"[,\s]+", line.strip()) if p]
            if len(parts) < 3:
                continue
            label, start, end = int(parts[0]), int(parts[1]), int(parts[2])
            if SELECTED is not None and label not in SELECTED:
                continue
            if end < start:
                continue

            ids = np.linspace(start, end-1).round().astype(int)
            missing = [i for i in ids if i not in files]
            if missing:
                print(f"[skip] {name} line {n}: frames missing (e.g. {missing[0]})")
                continue

            clip = np.stack([load_frame(files[i]) for i in ids])   # [T,H,W,3] or [T,H,W]
            out = os.path.join(out_dir, f"{name}_{n:03d}_L{label}.npy")
            np.save(out, clip)
            rows.append((out, label, name, start, end))
    return rows


if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    txts = sorted(glob.glob(os.path.join(LABEL_DIR, "*.txt")))
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(process_video, txts))

    index = os.path.join(DST, f"index_{MODALITY}.csv")
    with open(index, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "orig_label", "video", "start", "end"])
        for rows in results:
            w.writerows(rows)
    print("segments saved:", sum(len(r) for r in results), "->", index)