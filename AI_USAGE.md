# AI Usage Disclosure

## Tools

| Tool | Model | Used for |
|---|---|---|
| Claude Code (VS Code extension) | Claude Opus 5.5 | Concept explanations, syntax help, code review and debugging, git/GitHub help, documentation editing, early dataset analysis |
| An AI assistant (exact tool and model not recorded) | Unknown | Private project roadmap (not in repository) |

Note: `llama3.2` (run locally with Ollama) is a **component of the system** (the generation step of RAG), not a tool used to develop it.

## Usage summary

| Date | Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|---|
| Sep 26 | Planning | Generated a private roadmap breaking the project into phases and explaining embeddings, vector DBs and RAG | None (`ROADMAP.md` kept private, not in repo) | Used only to understand the steps involved |
| Sep–Nov 24 | Early prototypes | Early data-exploration and embedding scripts were made with AI help | None (discarded, never committed) | After reviewing the course AI policy, I discarded them and wrote the pipeline myself (`my_embeddings.py`, `store_chromadb.py`) |
| Nov 23–24 | Dataset analysis | Computed PathVQA statistics for five questions I asked (split sizes, unique images, yes/no share, answer lengths, train/test overlap) | None (numbers may be cited in README) | My `my_embeddings.py` independently found the same 2,599 unique train images |
| Nov 23–26 | Git / GitHub | Suggested a PR schedule; explained git commands; checked the repo matched the course template; diagnosed a push permission error (stale credentials, fixed with `gh auth login`) | None | I ran all git commands myself |
| Nov 24–26 | Repo setup | Drafted the first `README.md`, `.gitignore` and `requirements.txt`; later reorganized README sections to match the project PDF | `README.md`, `.gitignore`, `requirements.txt` | I rewrote the README intro, added/fixed `.gitignore` entries and removed an unused package |
| Nov 26–28 | Concepts | Explained embeddings, CLIP/PLIP and contrastive learning, processor vs. model, batching, `eval()`/`no_grad()`, devices, vector normalization and cosine similarity, vector databases and HNSW | None | Answered check questions on each concept before writing code |
| Nov 26–28 | Design discussion | Pointed out (Nov 23) that the dataset repeats each image across several Q/A rows; presented options and trade-offs (one entry per row vs. per image, embedding text vs. storing it, JSON list vs. dict, one vs. two scripts, how to handle re-runs) | None | **I made each design choice** and wrote the reasoning in README → Implementation Details |
| Nov 27–28 | Syntax help: `my_embeddings.py` | Explained library syntax with generic examples: `cast_column(decode=False)`, `hashlib`, `defaultdict`, list comprehensions, `CLIPProcessor`/`CLIPModel`, `torch.cat`, `np.savez`, `json` | `my_embeddings.py` | I wrote the script line by line. Some short library calls follow Claude's syntax examples closely (e.g. loading PLIP, the processor call, the normalize line) |
| Nov 28 | Syntax help: `store_chromadb.py` | Explained the ChromaDB API (`PersistentClient`, collections, cosine config, `upsert`, `query`), f-strings, `zip`/`enumerate`; suggested `upsert` for partial re-runs | `store_chromadb.py` | I wrote the script. The metadata list comprehension and the unpacking of query results follow Claude's examples closely |
| Nov 27–28 | Code review and debugging | Ran my scripts to check output; explained errors (wrong import of `torch`, `"mp5"` device typo, using a placeholder column name, merged lines, missing commas); spotted silent bugs (processor given one image instead of the batch, `.tolist()` on a list, `len()` of the npz container) | `my_embeddings.py`, `store_chromadb.py` | I fixed every bug myself after the explanation |
| Nov 28 | Documentation | Reworded my Implementation Details notes and restructured the README (grammar, formatting); added bullets describing existing ChromaDB settings | `README.md` | Content and findings are mine; I reviewed the final wording |
| Dec 3 | Concepts | Explained RAG (retrieve / augment / generate), data leakage, grounding, prompt structure, LLM temperature, hosted API vs. local LLM (Ollama) | None | Answered check questions before writing code |
| Dec 3 | Design discussion | Presented options and trade-offs for the demo: input (test row vs. image file), number of results K, which LLM, what goes into the prompt, filtering `"no"` answers, output format | None | **I made each choice** (test row input, K = 5, Ollama, fixed format, filtering `"no"` answers) |
| Dec 3 | Syntax help: `rag_demo.py` | Explained with generic examples: `sys.argv`, `if` / `!=`, `append` vs. `+=`, building a string with `"\n".join`, multi-line f-strings, `ollama.chat`; gave a comment skeleton for the first piece of the script | `rag_demo.py` | I wrote the script; most of it reuses my own code from `my_embeddings.py` and `store_chromadb.py`. I rewrote the skeleton comments |
| Dec 3 | Code review and debugging | Ran the demo and explained errors (`sys` imported from the wrong package, editor auto-imports that re-ran `my_embeddings.py`, wrong collection name, a chained comparison that filtered out every Q/A, a set instead of a dict for `options`); reviewed my LLM prompt and pointed out issues (list inserted instead of joined text, missing rules, layout, ambiguous similarity labels) | `rag_demo.py` | I fixed every issue myself and wrote the prompt in my own words |
| Dec 3 | Documentation | Reformatted my README notes into sections (Team Information, RAG demo implementation, Ollama setup, RAG examples and limitations) and corrected factual mix-ups in my draft that it had pointed out | `README.md`, `AI_USAGE.md` | Findings come from my own runs of `rag_demo.py`; I reviewed the final wording |
| Dec 4 | Configuration | wrote `config.py` and `.env.example` and replaced the hardcoded settings in the three scripts with imports from `config.py` (dataset, model, device incl. CUDA, batch size, paths, collection, K, LLM model and temperature; K in the prompt text); added `python-dotenv` to `requirements.txt` and the Configuration section of the README | `config.py`, `.env.example`, `my_embeddings.py`, `store_chromadb.py`, `rag_demo.py`, `requirements.txt`, `README.md` | then ran the full pipeline with the new config (same 2,599 vectors and same retrieval as before). |

## Code written by me

- `my_embeddings.py`: grouping by image hash, PLIP batch embedding, saving vectors and Q/As.
- `store_chromadb.py`: loading embeddings into ChromaDB, skip/upsert logic, test search and formatted output.
- `rag_demo.py`: RAG demo: gathers a test image's true Q/As, embeds it with PLIP, retrieves the 5 most similar train images from ChromaDB, builds the evidence and prompt, and generates a description with Ollama.

All three were written by me with AI help limited to concept explanations, syntax examples and reviewing my code. 
Exception: the configuration refactor (`config.py`, `.env.example`,) was done side by side with AI reason it does not touch any code changes, just makes the code readable and easy to work with.