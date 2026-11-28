# Pathology RAG with PLIP + Vector DB

## Team Information

- **Aryan Dalvi**: sole contributor (all code, experiments and documentation)

## Project Description

This project answers the question, can similar past pathology images help describe a new one? We use a Hugging Face dataset for this purpose, the link of which is provided right here: [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa), this project uses [PLIP](https://huggingface.co/vinid/plip), which is a CLIP model trained on pathology data.
The project stores the embeddings in a vector database (ChromaDB). Given a new image, it retrieves the most similar known images and their Q/A text, which can then be used to describe the new image (Retrieval-Augmented Generation).

## Datasets

[PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa)

## System Architecture

_To be added._

## Implementation Details

- **Only images are embedded.** The system searches for similar _images_, and Q/A text is only returned alongside a matching image. The text is therefore stored as-is rather than embedded. Searching by text (e.g. when no sufficiently similar image exists) is a possible extension for later.
- **Two separate scripts.** One script generates the embeddings and saves them to disk; a second loads them into ChromaDB. If the database step fails, the embeddings don't have to be regenerated.
- **Q/A pairs are stored in a dict keyed by image hash.** Each image's Q/A list is tied to its hash ID rather than to its position, so the correct Q/As always stay matched to the correct image, even if the order changes.

## Installation and Execution

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Usage

```bash
python my_embeddings.py             #embed all unique images
```

The first run downloads the dataset and the PLIP model (~600 MB).

## Evaluation

_To be added._

## AI Usage

See [AI_USAGE.md](AI_USAGE.md).

## Video Demo

_To be added._
