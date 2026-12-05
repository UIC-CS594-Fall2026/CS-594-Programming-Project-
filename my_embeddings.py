from datasets import load_dataset, Image
from collections import defaultdict
from transformers import CLIPModel, CLIPProcessor
import torch
import hashlib
import numpy as np
import json
import os
from config import (DATASET_NAME, EMBED_MODEL, DEVICE, BATCH_SIZE,
                    EMBEDDINGS_DIR, VECTORS_FILE, QAS_FILE)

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

device = DEVICE

processor = CLIPProcessor.from_pretrained(EMBED_MODEL)
model = CLIPModel.from_pretrained(EMBED_MODEL)
model = model.to(device)
model.eval()

#embed images in batches of BATCH_SIZE
total = len(groups)
pieces = []
for i in range(0, total, BATCH_SIZE):
    end = min(i+BATCH_SIZE, total)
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
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
np.savez(VECTORS_FILE, vectors = all_emb.numpy(), ids = np.array(keys), rows = np.array(first_ids))
with open(QAS_FILE, "w") as f:
    json.dump(groups, f)

#reloading saved files for verification
data = np.load(VECTORS_FILE)
with open(QAS_FILE) as f:
    loaded = json.load(f)
print(data["vectors"].shape)     
print(len(loaded))               
print(loaded[data["ids"][0]]) 