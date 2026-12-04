# Pathology RAG with PLIP + Vector DB

## Team Information

- **Aryan Dalvi**: data pipeline (embeddings, ChromaDB), RAG demo with LLM generation
- **Pranay Dhopate**: evaluation and analysis, system architecture, video demo

## Project Description

This project asks: **can similar past pathology images help describe a new one?**

It uses the [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa) dataset from Hugging Face and [PLIP](https://huggingface.co/vinid/plip), a CLIP model trained on pathology data, to turn images into embeddings. The embeddings are stored in a vector database (ChromaDB). Given a new image, the system retrieves the most similar known images and their Q/A text, which can then be used to describe the new image (Retrieval-Augmented Generation).

## Datasets

- [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa)

## System Architecture

_To be added._

## Implementation Details

**Embedding (`my_embeddings.py`)**

- **Only images are embedded.** The system searches for similar _images_, and Q/A text is only returned alongside a matching image. The text is therefore stored as-is rather than embedded. Searching by text (e.g. when no sufficiently similar image exists) is a possible extension for later.
- **Two separate scripts.** One script generates the embeddings and saves them to disk; a second loads them into ChromaDB. If the database step fails, the embeddings don't have to be regenerated.
- **Q/A pairs are stored in a dict keyed by image hash.** Each image's Q/A list is tied to its hash ID rather than to its position, so the correct Q/As always stay matched to the correct image, even if the order changes.

**Vector database (`store_chromadb.py`)**

- **Q/A pairs are not stored in ChromaDB.** Each entry holds only the image's hash ID, its vector, and its row number (to reload the image). The trade-off is that anything that searches the database must also load `embeddings/train_qas.json` to show the Q/As.
- **Cosine distance.** The collection uses cosine distance, matching the normalized PLIP vectors. ChromaDB's HNSW index makes the search fast but approximate.
- **Insertion uses `upsert`.** If the script crashes partway through inserting, re-running it completes the collection instead of creating duplicates.
- **Skip if already filled.** If the collection already holds as many entries as there are vectors, insertion is skipped.

**RAG demo (`rag_demo.py`)**

- **Input is a test-split row number** (`python rag_demo.py <row>`). Test images are not in the database, so the search can't simply find the query's own copy. Each test image also comes with its true Q/As, so the output can be compared against the truth.
- **The query image's true Q/As are gathered by hash.** Like train, each test image appears in several rows; rows with the same MD5 hash are collected and shown as the ground truth.
- **Retrieval uses the PLIP embedding.** The test image is embedded exactly like the train images (same model, RGB conversion, normalization), and ChromaDB returns the **K = 5** most similar train images. K = 5 balances enough evidence against including less similar images.
- **No data leakage.** The query's true Q/As are only displayed, never sent to the LLM; otherwise the LLM could copy the answer instead of using the retrieved images.
- **Evidence = Q/As of the 5 retrieved images, with their similarity to the unseen image.** Q/As whose answer is `"no"` are left out of the evidence (but still displayed): most of them are auto-generated false statements (e.g. *"does sci transl give rise to … digeorge syndrome? no"*) that the LLM tended to read as facts.
- **Generation with a local LLM (Ollama, `llama3.2`, 3B).** It is free, needs no API key, and keeps the data on the local machine. The trade-off is weaker output than large hosted models.
- **The prompt asks for a fixed format** (`Organ/system`, `Likely findings`, `Confidence: Low/Medium/High`), instructs the LLM to **use only the evidence** (grounding, to reduce hallucination) and to say **"Evidence is mixed"** when the retrieved images disagree.
- **Temperature 0**, so the same input always gives the same output (reproducible results).

## Installation and Execution

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # optional: edit .env to change settings on this machine
```

### Configuration

All settings (dataset, PLIP model, device, batch size, file paths, ChromaDB collection, K, LLM model and temperature) live in `.env`. `config.py` loads them, and every script imports its settings from `config.py`. `.env` is git-ignored, so each machine can have its own values. If there is no `.env`, the defaults in `.env.example` are used.

- `DEVICE=auto` picks `cuda` (NVIDIA GPU), then `mps` (Apple GPU), then `cpu`.
- If Ollama has the model under a different tag (e.g. `llama3.2:3b`), set `LLM_MODEL` to that tag.

### Usage

```bash
python my_embeddings.py     # embed all unique train images → embeddings/
python store_chromadb.py    # load embeddings into ChromaDB → chroma_db/, then run a test search
python rag_demo.py 42       # RAG demo for test row 42: true Q/As, top-5 similar images, LLM description
```

The first run downloads the dataset and the PLIP model (~600 MB).

The RAG demo needs [Ollama](https://ollama.com) running locally with the `llama3.2` model (~2 GB):

```bash
ollama serve           # in a separate terminal (or: brew services start ollama)
ollama pull llama3.2
```

## Evaluation

**Preliminary observation.** Searching with a liver image (train row 0) returned, as its closest matches, an image of a **lung** (#2) and of a **kidney** (#3): completely different organs. The liver and lung images both use special stains (immunohistochemistry and acid-fast). This suggests that PLIP may be matching images on stain and visual appearance rather than on the organ shown. This is a hypothesis to test in the full evaluation.

### RAG demo: two illustrative examples

These are two hand-picked test rows, meant to illustrate behaviour, not to measure it.

- **Test row 0** is a diagram of histones and DNA (no organ). Its 5 retrieved images were about chromosomes (FISH probes), the liver lobule model, the coagulation reaction complex, portal infiltrates in hepatitis, and stained neutrophils: four different topics. The closest match (chromosomes) is topically related, and the Q/As of several others describe schematics rather than tissue. This is consistent with the preliminary observation that PLIP matches visual style (here, "diagram") as much as content.
- **Test row 42** shows bone infection (osteomyelitis: abscess, sequestrum, reactive bone). Only one of its 5 retrieved images (#5, bone callus) is about bone.

LLM output (`Organ/system`) at each stage of the prompt:

| Stage | Row 0 (truth: histones/DNA diagram) | Row 42 (truth: bone) |
|---|---|---|
| Single-answer prompt, default temperature | Kidney, "white chalky deposits", taken from the `"no"` question *"did the areas of white chalky deposits stain red…? no"* | Bone |
| Temperature 0, `"no"` answers included | Liver | Bone marrow (but first repeated the whole evidence back) |
| `"no"` answers filtered out | Liver | **Bone**: fracture callus, bone remodeling |
| Similarity labelled "to the unseen image" + Low/Medium/High scale (final version) | Liver, with a 22q11.2 chromosome finding | Blood cells and bone marrow: mixes findings from 4 unrelated images |

**What worked and what didn't**

- The very first prompt made the LLM describe each retrieved image separately. Asking explicitly for a *single* answer about the unseen image fixed this.
- Filtering out `"no"` answers removed fake statements like "white chalky deposits" and gave the best row 42 answer.
- Labelling the similarity scores fixed a misreading (the LLM thought a score compared two retrieved images), but row 42 then got worse: the LLM followed "combine all 5" too literally and blended unrelated findings.
- The LLM **never said "Evidence is mixed"**, even for row 0, where the retrieved images clearly disagree. It instead picks the largest cluster (liver) or blends topics together.

**Limitations**

- **Retrieval is the bottleneck.** When the 5 nearest images are about different topics, no prompt wording leads a 3B model to the right organ.
- **Prompt sensitivity.** Small wording changes noticeably changed the outputs. Tuning the prompt further on these same two rows would overfit it to them, so tuning was stopped here.
- **Small local model.** `llama3.2` (3B) does not reliably follow instructions (it ignored "Evidence is mixed" and once echoed the evidence).
- **The LLM never sees the image**, only the Q/As of similar images.
- **The `"no"` filter also drops some genuine negative findings.**

### Systematic evaluation

_To be added._

## AI Usage

See [AI_USAGE.md](AI_USAGE.md).

## Video Demo

_To be added._
