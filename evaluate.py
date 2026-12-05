"""Retrieval evaluation, part 1: save one record per unique test image.

Run after my_embeddings.py and store_chromadb.py:
    python evaluate.py
"""
from datasets import load_dataset, Image
from collections import defaultdict
from transformers import CLIPModel, CLIPProcessor
from PIL import Image as PILImage
import torch
import chromadb
import hashlib
import numpy as np
import json
import csv
import os
import time

from config import (DATASET_NAME, EMBED_MODEL, COLLECTION_NAME, TOP_N, BATCH_SIZE,
                    TEST_EMB_PATH, EVAL_OUT_DIR, VECTORS_FILE, CHROMA_PATH, DEVICE,
                    NEAR_COPY_THRESHOLD, REVIEW_MIN)

RECORDS_PATH = os.path.join(EVAL_OUT_DIR, "retrieval_records.jsonl")
RUN_INFO_PATH = os.path.join(EVAL_OUT_DIR, "run_info.json")
CANDIDATES_PATH = os.path.join(EVAL_OUT_DIR, "near_copy_candidates.csv")
PAIRS_DIR = os.path.join(EVAL_OUT_DIR, "near_copy_pairs")


# ---------------------------------------------------------------------------
# 1. Load the test split and group rows by image hash (same method as train)
# ---------------------------------------------------------------------------
ds = load_dataset(DATASET_NAME)
part = ds["test"]
raw = part.cast_column("image", Image(decode=False))

groups = defaultdict(list)
for i in range(len(raw)):
    key = hashlib.md5(raw[i]["image"]["bytes"]).hexdigest()
    groups[key].append((i, raw[i]["question"], raw[i]["answer"]))

test_keys = list(groups.keys())
first_rows = [groups[k][0][0] for k in test_keys]
print(f"test split: {len(raw)} rows, {len(test_keys)} unique images")


# ---------------------------------------------------------------------------
# 2. Exact-duplicate check (byte-identical files only; near-copies come in step 5)
# ---------------------------------------------------------------------------
train_data = np.load(VECTORS_FILE)
train_ids = set(train_data["ids"].tolist())

exact_overlap = []
for k in test_keys:
    if k in train_ids:
        exact_overlap.append(k)
print(f"test images byte-identical to a train image: {len(exact_overlap)}")


# ---------------------------------------------------------------------------
# 3. Embed test images exactly like train (or load the cached vectors)
# ---------------------------------------------------------------------------
def cache_is_valid(path, keys):
    """Cache is reused only if it holds the same images, in the same order, from the same model."""
    if not os.path.exists(path):
        return False
    cached = np.load(path)
    if str(cached["model"]) != EMBED_MODEL:
        return False
    return cached["ids"].tolist() == keys


embeddings_cached = cache_is_valid(TEST_EMB_PATH, test_keys)
embed_seconds = None      # stays None when the cache is used, so it isn't mistaken for a measurement

if embeddings_cached:
    print(f"loading cached test embeddings from {TEST_EMB_PATH}")
    test_vectors = np.load(TEST_EMB_PATH)["vectors"]
else:
    print(f"embedding {len(test_keys)} test images on {DEVICE}")

    processor = CLIPProcessor.from_pretrained(EMBED_MODEL)
    model = CLIPModel.from_pretrained(EMBED_MODEL)
    model = model.to(DEVICE)
    model.eval()

    start = time.perf_counter()
    pieces = []
    for i in range(0, len(test_keys), BATCH_SIZE):
        end = min(i + BATCH_SIZE, len(test_keys))
        batch_rows = first_rows[i:end]

        images = []
        for r in batch_rows:
            img = part[r]["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            images.append(img)

        inputs = processor(images=images, return_tensors="pt")
        inputs = inputs.to(DEVICE)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        emb = features.pooler_output
        emb = emb / emb.norm(dim=1, keepdim=True)
        pieces.append(emb.cpu())
        print(f"  embedded {end}/{len(test_keys)}")
    embed_seconds = time.perf_counter() - start

    test_vectors = torch.cat(pieces).numpy()
    os.makedirs(os.path.dirname(TEST_EMB_PATH), exist_ok=True)
    np.savez(TEST_EMB_PATH, vectors=test_vectors, ids=np.array(test_keys),
             rows=np.array(first_rows), model=np.array(EMBED_MODEL))
    print(f"saved test embeddings to {TEST_EMB_PATH}")


# ---------------------------------------------------------------------------
# 4. Query ChromaDB (read only: test vectors are never inserted)
# ---------------------------------------------------------------------------
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(name=COLLECTION_NAME)
print(f"collection '{COLLECTION_NAME}' has {collection.count()} entries")

all_ids = []
all_distances = []
all_metas = []
query_seconds = []        # batch time split evenly across the batch's queries
batch_times = []

for i in range(0, len(test_keys), BATCH_SIZE):
    end = min(i + BATCH_SIZE, len(test_keys))
    batch_vectors = test_vectors[i:end]

    start = time.perf_counter()
    results = collection.query(query_embeddings=batch_vectors, n_results=TOP_N)
    elapsed = time.perf_counter() - start
    batch_times.append(elapsed)

    all_ids.extend(results["ids"])
    all_distances.extend(results["distances"])
    all_metas.extend(results["metadatas"])
    per_query = elapsed / (end - i)
    query_seconds.extend([per_query] * (end - i))


# ---------------------------------------------------------------------------
# 5. Write one JSON record per test image (with near-copy flag)
# ---------------------------------------------------------------------------
os.makedirs(EVAL_OUT_DIR, exist_ok=True)
candidates = []           # (similarity, test_row, train_row, test_hash, train_hash)
likely_copy_count = 0

with open(RECORDS_PATH, "w") as f:
    for idx, key in enumerate(test_keys):
        retrieved = []
        for rank, (rid, dist, meta) in enumerate(
                zip(all_ids[idx], all_distances[idx], all_metas[idx]), start=1):
            retrieved.append({
                "rank": rank,
                "train_hash": rid,
                "train_row": int(meta["row"]),
                "similarity": round(1 - float(dist), 6),
            })

        top1 = retrieved[0]
        likely_copy = top1["similarity"] >= NEAR_COPY_THRESHOLD or key in train_ids
        if likely_copy:
            likely_copy_count += 1
        if top1["similarity"] >= REVIEW_MIN:
            candidates.append((top1["similarity"], int(first_rows[idx]), top1["train_row"],
                               key, top1["train_hash"]))

        record = {
            "test_hash": key,
            "test_row": int(first_rows[idx]),
            "test_qas": [[int(r), q, a] for r, q, a in groups[key]],
            "retrieved": retrieved,
            "top1_similarity": top1["similarity"],
            "likely_copy": likely_copy,
            "query_seconds": round(query_seconds[idx], 6),
        }
        f.write(json.dumps(record) + "\n")

print(f"wrote {len(test_keys)} records to {RECORDS_PATH}")


# ---------------------------------------------------------------------------
# 6. Near-copy review: CSV list + side-by-side images (test left, train right)
# ---------------------------------------------------------------------------
candidates.sort(reverse=True)     # most similar first

with open(CANDIDATES_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["similarity", "test_row", "train_row", "above_threshold", "pair_image"])
    for sim, test_row, train_row, test_hash, train_hash in candidates:
        pair_name = f"{sim:.4f}_test{test_row}_train{train_row}.png"
        writer.writerow([sim, test_row, train_row, sim >= NEAR_COPY_THRESHOLD, pair_name])

os.makedirs(PAIRS_DIR, exist_ok=True)
train_part = ds["train"]
for sim, test_row, train_row, test_hash, train_hash in candidates:
    left = part[test_row]["image"].convert("RGB")
    right = train_part[train_row]["image"].convert("RGB")
    height = max(left.height, right.height)
    canvas = PILImage.new("RGB", (left.width + right.width, height), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    canvas.save(os.path.join(PAIRS_DIR, f"{sim:.4f}_test{test_row}_train{train_row}.png"))

print(f"{len(candidates)} pairs with top-1 similarity >= {REVIEW_MIN}: "
      f"listed in {CANDIDATES_PATH}, images in {PAIRS_DIR}")


# ---------------------------------------------------------------------------
# 7. Run info
# ---------------------------------------------------------------------------
def count_at_least(threshold):
    count = 0
    for c in candidates:
        if c[0] >= threshold:
            count += 1
    return count


if len(batch_times) > 1:
    later_queries = len(test_keys) - min(BATCH_SIZE, len(test_keys))
    rest_total = 0.0
    for t in batch_times[1:]:
        rest_total += t
    mean_after_first = rest_total / later_queries
else:
    mean_after_first = None

run_info = {
    "dataset": DATASET_NAME,
    "query_split": "test",
    "database": COLLECTION_NAME,
    "model": EMBED_MODEL,
    "device": str(DEVICE),
    "top_n": TOP_N,
    "batch_size": BATCH_SIZE,
    "similarity": "1 - cosine distance (ChromaDB HNSW, approximate)",
    "test_rows": len(raw),
    "unique_test_images": len(test_keys),
    "train_images_in_db": collection.count(),
    "exact_duplicates_md5": len(exact_overlap),
    "near_copy_threshold": NEAR_COPY_THRESHOLD,
    "likely_copies": likely_copy_count,
    "top1_similarity_at_least": {
        "0.99": count_at_least(0.99),
        "0.98": count_at_least(0.98),
        "0.95": count_at_least(0.95),
    },
    "embeddings_cached": embeddings_cached,
    "embed_seconds_total": None if embed_seconds is None else round(embed_seconds, 2),
    "query_seconds_first_batch": round(batch_times[0], 4),
    "query_seconds_mean_after_first_batch":
        None if mean_after_first is None else round(mean_after_first, 6),
    "query_timing_note": "per-query time = batch time / batch size; first batch includes start-up cost",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open(RUN_INFO_PATH, "w") as f:
    json.dump(run_info, f, indent=2)

print(f"likely copies (top-1 >= {NEAR_COPY_THRESHOLD}): {likely_copy_count}")
print(f"wrote run info to {RUN_INFO_PATH}")