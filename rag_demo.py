from datasets import load_dataset, Image
import sys
import hashlib

DATASET_NAME = "flaviagiammarino/path-vqa"
K = 5
row = int(sys.argv[1])
# taking the test split
ds = load_dataset(DATASET_NAME)
part = ds["test"]

# retrieve a row and print its qna pair
sample = part[row]
#print(f"Question: {sample['question']} Answer: {sample['answer']}")

raw = part.cast_column("image", Image(decode= False))
target = hashlib.md5(raw[row]["image"]["bytes"]).hexdigest()
true_qas = []
for i in range(len(raw)):
    h = hashlib.md5(raw[i]["image"]["bytes"]).hexdigest()
    if h == target:
        true_qas.append((raw[i]["question"], raw[i]["answer"]))

print(len(true_qas))
for q,a in true_qas:
    print(f"Question: {q} Answer: {a}")