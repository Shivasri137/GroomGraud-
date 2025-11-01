# collect_embeddings.py
import os
import glob
import numpy as np
import torch
import clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
model, preprocess = clip.load("ViT-B/32", device=device)

DATA_DIR = "data"
OUT_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)

data = []
labels = []
paths = []

for label_name, lab in [("beard", 1), ("no_beard", 0)]:
    folder = os.path.join(DATA_DIR, label_name)
    if not os.path.exists(folder):
        print("Missing folder:", folder)
        continue
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        try:
            img = Image.open(path).convert("RGB")
            img_t = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(img_t)
            emb = emb.cpu().numpy().reshape(-1)
            data.append(emb)
            labels.append(lab)
            paths.append(path)
            print("OK:", path)
        except Exception as e:
            print("SKIP:", path, e)

if len(data) == 0:
    raise SystemExit("No embeddings collected. Add images to data/beard and data/no_beard")

X = np.vstack(data)
y = np.array(labels)

np.save(os.path.join(OUT_DIR, "embeddings.npy"), X)
np.save(os.path.join(OUT_DIR, "labels.npy"), y)
# save paths for debugging
with open(os.path.join(OUT_DIR, "paths.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(paths))

print("Saved embeddings:", X.shape, " labels:", y.shape)
