from datasets import load_dataset, Image
from transformers import CLIPModel, CLIPProcessor
import sys
import hashlib
import torch
import chromadb
import json 
import ollama

DATASET_NAME = "flaviagiammarino/path-vqa"
K = 5
LLM_MODEL = "llama3.2"
row = int(sys.argv[1])
# taking the test split
ds = load_dataset(DATASET_NAME)
part = ds["test"]
sample = part[row]

raw = part.cast_column("image", Image(decode= False))
target = hashlib.md5(raw[row]["image"]["bytes"]).hexdigest()
true_qas = []
for i in range(len(raw)):
    h = hashlib.md5(raw[i]["image"]["bytes"]).hexdigest()
    if h == target:
        true_qas.append((raw[i]["question"], raw[i]["answer"]))

print(f"=== Test image {row}: {len(true_qas)} true Q/As ===")
for q,a in true_qas:
    print(f"Question: {q} Answer: {a}")

device = "mps" if torch.backends.mps.is_available() else "cpu"

processor = CLIPProcessor.from_pretrained("vinid/plip")
model = CLIPModel.from_pretrained("vinid/plip")
model = model.to(device)
model.eval()

img = sample["image"]
if img.mode != "RGB":
    img = img.convert("RGB")

inputs = processor(images = [img], return_tensors="pt")
inputs = inputs.to(device)
with torch.no_grad():
    features = model.get_image_features(**inputs)
    emb = features.pooler_output
    emb = emb/emb.norm(dim =1, keepdim = True)

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="path_vqa_train_images")
results = collection.query(query_embeddings=emb.cpu().numpy(), n_results=K)
with open("embeddings/train_qas.json") as f:
    loaded = json.load(f)

print(f"\n=== Top {K} similar train images ===")
result_ids = results["ids"][0]
distances = results["distances"][0]
metas = results["metadatas"][0]
evidence = []
for rank, (rid, dist, meta) in enumerate(zip(result_ids, distances, metas), start=1):
    print(f"#{rank}\t row: {meta['row']} \t similarity: {1-dist:.3f}")
    evidence.append(f"Image #{rank} similarity to the unseen image: {1-dist:.3f}")
    for r, q, a in loaded[rid]:
        print(f" Q: {q}  |  A: {a}")
        if a != "no":
            evidence.append(f"Question: {q} Answer: {a}")
evidence_text = "\n".join(evidence)

print("\n=== Evidence sent to Ollama ===")
print(evidence_text)

output_format = "Organ/system:\nLikely findings:\nConfidence: Low/Medium/High "
prompt = f"""You will be analyzing an input image you cannot see
below I have provided the 5 question and answer pair, there are
similarity scores in there as well (higher = more similar to the unseen image), 
if you think the evidence is mixed, say "Evidence is mixed".
ONLY USE THE EVIDENCE, NOTHING ELSE
here's the evidence: 
{evidence_text}

Provide a single answer as your output about the unseen image combining all 5
Use the following format as your output format:
{output_format}"""

reply = ollama.chat(model=LLM_MODEL, 
    options={"temperature": 0},
    messages=[{"role": "user", "content":prompt}]
)
print("\n===LLM Description===")
print(reply["message"]["content"])