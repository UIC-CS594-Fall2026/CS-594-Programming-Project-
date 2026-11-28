# Pathology RAG with PLIP + Vector DB

## Team Information

- **Aryan Dalvi**: sole contributor (all code, experiments and documentation)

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

## Installation and Execution

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Usage

```bash
python my_embeddings.py     # embed all unique train images → embeddings/
python store_chromadb.py    # load embeddings into ChromaDB → chroma_db/, then run a test search
```

The first run downloads the dataset and the PLIP model (~600 MB).

## Evaluation

**Preliminary observation.** Searching with a liver image (row 0) returned, as its closest matches, an image of a **lung** (#2) and of a **kidney** (#3): completely different organs. The liver and lung images both use special stains (immunohistochemistry and acid-fast). This suggests that PLIP may be matching images on stain and visual appearance rather than on the organ shown. This is a hypothesis to test in the full evaluation.

## AI Usage

See [AI_USAGE.md](AI_USAGE.md).

## Video Demo

_To be added._
