# Pathology RAG with PLIP + Vector DB

## Team Information

- **Aryan Dalvi**: data pipeline (embeddings, ChromaDB), RAG demo with LLM generation
- **Pranay Dhopate**: evaluation and analysis, system architecture, video demo

## Project Description

This project asks: **can similar past pathology images help describe a new one?**

It uses the [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa) dataset from Hugging Face and [PLIP](https://huggingface.co/vinid/plip), a CLIP model trained on pathology data, to turn images into embeddings. The embeddings are stored in a vector database (ChromaDB). Given a new image, the system retrieves the most similar known images and their Q/A text, which can then be used to describe the new image (Retrieval-Augmented Generation).

## Datasets

**[PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa)** (Hugging Face, `flaviagiammarino/path-vqa`) is a pathology visual question answering dataset. Its images are mostly microscope slides of tissue, along with gross specimens (whole organs) and textbook diagrams (e.g. test row 0 is a diagram of histones and DNA). Each image comes with question/answer pairs, both yes/no questions (*"is this lung?"*) and open-ended ones (*"what is present?"*).

According to the dataset card, the images and captions come from two pathology textbooks (*Textbook of Pathology* and *Basic Pathology*) and the PEIR digital library, and the dataset is released under the MIT License. The train/validation/test split is the one provided by the authors.

> He, X., Zhang, Y., Mou, L., Xing, E., Xie, P. *PathVQA: 30000+ Questions for Medical Visual Question Answering.* arXiv:2003.10286, 2020. https://arxiv.org/abs/2003.10286

**How the splits are used**

| Split | Rows | Unique images | Role |
|---|---|---|---|
| `train` | 19,654 | 2,599 | **Knowledge base**: every unique image is embedded and stored in ChromaDB |
| `test` | 6,719 | 858 | **Queries**: unseen images for the RAG demo and the evaluation |
| `validation` | 6,259 | — | Not used: nothing in the system is tuned on held-out data |

**Repeated rows.** The dataset has one row per Q/A pair, so each image appears in several rows, and those rows are not next to each other (the same image is at train rows 0, 1, 10766 and 11877). Images are therefore identified by the **MD5 hash of their raw bytes**, and all rows with the same hash are grouped into one image with all its Q/As.

**Assumptions**

- **Same hash = same image.** Two different images having the same MD5 hash is practically impossible.
- **The reverse does not hold.** The same photo saved as a different file gets a different hash. No test image is byte-identical to a train image, but 22 test images are near-copies of a train image (similarity ≥ 0.98); evaluation results are reported with and without them.
- **The Q/As are taken as correct.** They were not checked by us or by a pathologist.
- **Most `"no"` answers are auto-generated false statements** (e.g. *"does sci transl give rise to … digeorge syndrome? no"*), so they are not used as evidence for the LLM.

**Functionalities**

- **Similarity search:** find the train images most similar to any image (PLIP embedding + ChromaDB).
- **RAG demo** (`rag_demo.py`): for a test image, show its true Q/As next to the Q/As of the 5 most similar train images and an LLM-generated description, so the user can compare them directly.
- **Retrieval evaluation** (`evaluate.py`, `score_retrieval.py`, `stain_analysis.py`): measure across all 858 test images how often the retrieved images show the same body system as the query, compared with random retrieval; flag near-copies; and test the stain hypothesis.

## System Architecture

```text
config.py + .env  ──►  every script reads its settings from here
                       (model, paths, collection, K, TOP_N, thresholds)


1. OFFLINE INDEXING  (run once)

   PathVQA train split (19,654 rows)
        │
        ▼
   my_embeddings.py      group rows by MD5 hash → 2,599 unique images,
        │                PLIP embedding (RGB, L2-normalized, batches of 32)
        │
        ├──► embeddings/train_qas.json        hash → list of Q/As
        ▼
   embeddings/train_images.npz                2,599 × 512 vectors + hashes + rows
        │
        ▼
   store_chromadb.py
        │
        ▼
   chroma_db/                                 HNSW index, cosine distance, id = hash


2. RAG DEMO  (python rag_demo.py <test row>)

   PathVQA test image
        │
        ├──► its true Q/As: printed only, never sent to the LLM
        ▼
   PLIP embedding (same steps as train)
        │
        ▼
   chroma_db/ ──► top 5 most similar train images
                       │
                       ▼
                  their Q/As from train_qas.json ("no" answers dropped)
                  + similarity scores = evidence
                       │
                       ▼
                  grounded prompt ──► llama3.2 via Ollama (temperature 0)
                                           │
                                           ▼
                                      Organ/system · Likely findings · Confidence


3. RETRIEVAL EVALUATION

   PathVQA test split (6,719 rows → 858 unique images)
        │
        ▼
   evaluate.py           PLIP embedding (cached in embeddings/test_images.npz),
        │                top 20 train images from chroma_db/ (read only),
        │                flags likely near-copies (top-1 similarity ≥ 0.98)
        ▼
   eval_output/retrieval_records.jsonl
   (+ run_info.json, near_copy_candidates.csv, near_copy_pairs/)
        │
        ├─────────────────────────────────┐
        ▼                                 ▼
   score_retrieval.py                stain_analysis.py
   Q/A keywords → body systems;      do top-1 hits and misses share
   Organ Hit / Precision / MRR @k,   a stain term with the query?
   answer recall, mixed evidence,    Fisher exact test
   random baselines
        │                                 │
        ▼                                 ▼
   eval_output/                      eval_output/
   retrieval_metrics.json            stain_analysis.json
```

Arrows show data flow; files and folders are what each step writes or reads.

**Components**

- **PathVQA (data source).** Pathology images with question/answer pairs. Each image appears in several rows (one per Q/A), so images are identified by the MD5 hash of their raw bytes. The train split is the knowledge base, and the test split provides unseen query images. The validation split (6,259 rows) is not used.
- **PLIP image encoder.** A CLIP model trained on pathology image-text pairs. Every image is converted to RGB, passed through the PLIP processor and model, and L2-normalized into a 512-dimensional vector. Train, demo and evaluation images all go through exactly the same steps, so their vectors are comparable.
- **Embedding files.** `train_images.npz` holds one vector per unique train image with its hash and a row number. `train_qas.json` maps each hash to that image's Q/As. Keeping the vectors on disk means the database can be rebuilt without re-embedding.
- **ChromaDB vector store.** One entry per unique train image (id = hash, metadata = row), searched with an HNSW index using cosine distance. Q/As are not stored in the database. They are looked up by hash in `train_qas.json`.
- **Retrieval.** A query image is embedded the same way and ChromaDB returns its nearest train images. Similarity is 1 − cosine distance.
- **RAG generation.** The Q/As of the 5 nearest train images and their similarity scores form the evidence. A grounded prompt asks a local LLM (llama3.2 via Ollama, temperature 0) for the organ/system, likely findings and a confidence level. The query's own Q/As are never sent to the LLM.
- **Evaluation.** `evaluate.py` queries ChromaDB with every unique test image and saves the top 20 results as records, flagging likely near-copies of train images. `score_retrieval.py` maps the Q/A text of each image to body systems and computes hit rate, precision and MRR at several values of k, each with an exact random baseline. Results are reported on all images and again with likely copies removed. `stain_analysis.py` tests whether wrong-organ matches are driven by stain: it compares how often top-1 hits and top-1 misses share a stain term with their query (Fisher exact test).
- **Configuration.** `config.py` reads `.env` for the model, collection, paths and evaluation settings, so all scripts use the same values.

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
- **Evidence = Q/As of the 5 retrieved images, with their similarity to the unseen image.** Q/As whose answer is `"no"` are left out of the evidence (but still displayed): most of them are auto-generated false statements (e.g. _"does sci transl give rise to … digeorge syndrome? no"_) that the LLM tended to read as facts.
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

| Stage                                                                             | Row 0 (truth: histones/DNA diagram)                                                                                       | Row 42 (truth: bone)                                                |
| --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Single-answer prompt, default temperature                                         | Kidney, "white chalky deposits", taken from the `"no"` question _"did the areas of white chalky deposits stain red…? no"_ | Bone                                                                |
| Temperature 0, `"no"` answers included                                            | Liver                                                                                                                     | Bone marrow (but first repeated the whole evidence back)            |
| `"no"` answers filtered out                                                       | Liver                                                                                                                     | **Bone**: fracture callus, bone remodeling                          |
| Similarity labelled "to the unseen image" + Low/Medium/High scale (final version) | Liver, with a 22q11.2 chromosome finding                                                                                  | Blood cells and bone marrow: mixes findings from 4 unrelated images |

**What worked and what didn't**

- The very first prompt made the LLM describe each retrieved image separately. Asking explicitly for a _single_ answer about the unseen image fixed this.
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

**Setup.** `evaluate.py` embeds every unique test image (858 images from 6,719 test rows, grouped by MD5 like train) with PLIP, exactly as the train images were embedded, and asks ChromaDB for its 20 nearest train images (out of 2,599). Test images are never inserted, so no query can find itself. `score_retrieval.py` then scores the saved results for k = 1, 3, 5, 10, 20 without re-querying, and `stain_analysis.py` tests the stain hypothesis. Mean query time is about 1 ms per image (batch average, local ChromaDB).

```bash
python evaluate.py          # test embeddings + top-20 neighbours → eval_output/retrieval_records.jsonl
python score_retrieval.py   # metrics → eval_output/retrieval_metrics.json
python stain_analysis.py    # stain hypothesis → eval_output/stain_analysis.json
```

**Near-copies.** No test image is byte-identical to a train image (MD5), but some are the same photo saved as a different file: the closest pair (test row 1437, train row 4398, similarity 0.998) is visibly the same specimen photo. 22 test images have a top-1 similarity ≥ 0.98 and are flagged `likely_copy` (210 have ≥ 0.95; pairs are saved in `eval_output/near_copy_pairs/` for review). Every metric is reported with and without them.

**What counts as a correct match.** PathVQA has no organ label, so one is derived from the Q/A text: keywords are mapped to 17 body systems (e.g. lung, pulmonary, bronchus → respiratory; liver, hepatic → hepatobiliary), including PathVQA's own labels (cardiovascular, hepatobiliary, …). `"no"` answers are ignored, since they name organs the image does _not_ show. A system was found for 732/858 test and 2,186/2,599 train images. A retrieved image is **relevant** if it shares at least one system with the query.

- **OrganHit@k**: at least one of the top k is relevant. **OrganPrec@k**: fraction of the top k that is relevant. **OrganMRR**: 1 / rank of the first relevant image (0 if none in the top k).
- **AnsRecall@k / AnsMRR**: one of the query's own open (non-yes/no) answers appears in the Q/A text of a top-k image (849 test images have open answers).
- **Mixed**: the top-k systems disagree (runner-up system at least half as frequent as the most common one). Not defined for k = 1.
- **Random baseline** (in brackets): the exact expected value when k train images are drawn uniformly at random, computed per query.

**Results: all 858 test images** (random baseline in brackets)

| k   | Mean sim | OrganHit@k    | OrganPrec@k  | OrganMRR      | AnsRecall@k   | AnsMRR        | Mixed |
| --- | -------- | ------------- | ------------ | ------------- | ------------- | ------------- | ----- |
| 1   | 0.930    | 58.2% (7.3%)  | 58.2% (7.3%) | 0.582 (0.073) | 49.9% (4.3%)  | 0.499 (0.043) | –     |
| 3   | 0.918    | 72.8% (20.1%) | 47.5% (7.3%) | 0.647 (0.127) | 61.5% (11.3%) | 0.551 (0.072) | 59.8% |
| 5   | 0.911    | 78.5% (30.9%) | 42.9% (7.3%) | 0.660 (0.151) | 65.8% (17.3%) | 0.561 (0.086) | 52.8% |
| 10  | 0.902    | 86.1% (51.3%) | 36.6% (7.3%) | 0.670 (0.178) | 71.6% (29.9%) | 0.569 (0.103) | 61.8% |
| 20  | 0.891    | 92.5% (74.6%) | 31.0% (7.3%) | 0.675 (0.195) | 77.3% (46.9%) | 0.573 (0.114) | 66.4% |

**Without the 22 likely copies (836 images)** the numbers drop by about one point: OrganHit@1 57.1%, OrganHit@5 77.9%, OrganPrec@5 42.3%, AnsRecall@1 48.6%. Near-copies therefore do not explain the results.

**Findings**

- **Retrieval is far better than chance.** The top-1 image is from the right body system 58.2% of the time against 7.3% at random (8×), and the query's own answer appears in the top-1 image's Q/As 49.9% of the time against 4.3%.
- **But it is wrong often enough to mislead the LLM.** The top-1 image is from a different system in 42% of cases. At k = 5, the setting used by `rag_demo.py`, 78.5% of queries get at least one right-system image, but on average only 42.9% of the five are right, and the evidence is mixed for 52.8% of queries. This matches the demo: the LLM receives evidence from several organs and either picks the largest cluster or blends them.
- **More neighbours add little.** OrganMRR rises only from 0.660 (k = 5) to 0.675 (k = 20): when the right system is not near the top, it is rarely found further down. Hit@k keeps rising with k, but the random baseline rises faster (74.6% at k = 20), so the gap over chance is largest at small k.

**Stain hypothesis.** The preliminary observation suggested PLIP matches on stain rather than organ. If so, top-1 _misses_ should share a stain with their query more often than _hits_. Stains were detected in the Q/A text (trichrome, PAS, immunohistochemistry, silver, acid-fast) among the 732 test images that have a system:

|                             | Query and top-1 share a stain |
| --------------------------- | ----------------------------- |
| Top-1 misses (wrong system) | 0.3% (1 / 306)                |
| Top-1 hits (right system)   | 2.6% (11 / 426)               |

Misses share a stain _less_ often than hits (Fisher's exact test, p = 0.018), so the data do **not** support stain as the main cause of wrong-organ matches. PLIP is clearly stain-sensitive: when a test image names a special stain (22 images), its top-1 match names the same stain 64% of the time (14/22), against 0.5% for a random train image. But these same-stain matches are almost always of the same organ as well. The single same-stain miss is a kidney immunohistochemistry image whose top match is train row 0, the liver immunohistochemistry image from the preliminary observation. The observation was real, but it is the exception.

The test is weak, though: only 22 test and 56 train images name a stain at all. Most slides are H&E, which the Q/As do not mention, so the text cannot show whether the 306 misses share their (unnamed) stain or visual style. The stain question is therefore answered only for special stains.

**Limitations of this evaluation**

- **Labels come from keyword matching on Q/A text,** not from expert annotation. 126 test images (15%) get no system, and some Q/As mention organs other than the one shown. Body-region answers (thorax, face) and conditions (conjoined twins, notochord) are left unlabelled.
- **Answer recall is lexical.** It counts an exact phrase match, so synonyms are missed. Broad answers (e.g. "cardiovascular") match more easily than specific ones; the random baseline accounts for this per query.
- **One embedding model, one run.** ChromaDB's HNSW index is approximate, and other models or k were not compared.
- **The LLM step is not evaluated systematically.** These results measure retrieval only; the LLM was only tested on the two examples above.

## AI Usage

See [AI_USAGE.md](AI_USAGE.md).

## Video Demo

[Watch the video demo (Google Drive)](https://drive.google.com/drive/folders/1Cv78ePqEZmUZ2oOwP92y-abqGzM7N66G?usp=sharing)
