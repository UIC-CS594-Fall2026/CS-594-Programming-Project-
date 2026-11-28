from datasets import load_dataset, Image
from collections import defaultdict
from transformers import CLIPModel, CLIPProcessor
import torch
import hashlib
import numpy as np
import json
import os

DATASET_NAME = "flaviagiammarino/path-vqa"
ds = load_dataset(DATASET_NAME)
part = ds["train"]

#group rows by image hash
groups = defaultdict(list)
raw = part.cast_column("image", Image(decode=False))
for i in range(len(raw)):
    key = hashlib.md5(raw[i]["image"]["bytes"]).hexdigest()
    groups[key].append((i, raw[i]["question"], raw[i]["answer"]))
keys = list(groups.keys())
first_ids = [groups[k][0][0] for k in keys]

device = "mps" if torch.backends.mps.is_available() else "cpu"

processor = CLIPProcessor.from_pretrained("vinid/plip")
model = CLIPModel.from_pretrained("vinid/plip")
model = model.to(device)
model.eval()

#embed images in batches of 32
total = len(groups)
pieces = []
for i in range(0, total, 32):
    end = min(i+32, total)
    batch_ids = first_ids[i: end]

    images = []
    for j in batch_ids:
        img = part[j]["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        images.append(img)
    inputs = processor(images = images, return_tensors = "pt")
    inputs = inputs.to(device)
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    emb = features.pooler_output
    emb = emb/emb.norm(dim =1, keepdim = True)
    pieces.append(emb.cpu())
all_emb = torch.cat(pieces)

#save vectors and q/a pairs
os.makedirs("embeddings", exist_ok=True)
np.savez("embeddings/train_images.npz", vectors = all_emb.numpy(), ids = np.array(keys), rows = np.array(first_ids))
with open("embeddings/train_qas.json", "w") as f:
    json.dump(groups, f)

#reloading saved files for verification
data = np.load("embeddings/train_images.npz")
with open("embeddings/train_qas.json") as f:
    loaded = json.load(f)
print(data["vectors"].shape)     
print(len(loaded))               
print(loaded[data["ids"][0]]) 