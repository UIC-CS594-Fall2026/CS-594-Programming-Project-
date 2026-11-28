import numpy as np
import chromadb
import json
data = np.load("embeddings/train_images.npz")
vectors = data["vectors"]
ids = data["ids"].tolist()
rows = data["rows"]
print(f"loaded {len(vectors)} vectors")

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="path_vqa_train_images",
    configuration={"hnsw": {"space": "cosine"}},
)
if collection.count() == len(vectors):
    print(f"collection already has {collection.count()} entries, skipping")
else:
    collection.upsert(
        ids = ids,
        embeddings = vectors,
        metadatas = [{"row": int(r)} for r in rows]
    )
    print(f"inserted {len(vectors)} entries into ChromaDB")

#testing chroma db with a query of a train image 
results = collection.query(query_embeddings=[vectors[0]], n_results=3)
with open("embeddings/train_qas.json") as f:
    loaded = json.load(f)

result_ids = results["ids"][0]
distances = results["distances"][0]
metas = results["metadatas"][0]
for rank, (rid, dist, meta) in enumerate(zip(result_ids, distances, metas), start=1):
    print(f"#{rank}\t row: {meta['row']} \t similarity: {1-dist:.3f}")
    for row, q, a in loaded[rid]:
        print(f" Q: {q}  |  A: {a}")