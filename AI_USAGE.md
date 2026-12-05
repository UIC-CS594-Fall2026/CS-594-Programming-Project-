# AI Usage Disclosure

Each team member logs their own AI use below.

Note: `llama3.2` (run locally with Ollama; on some installs the tag is `llama3.2:3b`) is a **component of the system** (the generation step of RAG), not a tool used to develop it.

## Aryan Dalvi

### Tools

| Tool | Model | Used for |
|---|---|---|
| Claude Code (VS Code extension) | Claude Opus 5.5 | Concept explanations, syntax help, code review and debugging, git/GitHub help, documentation editing, early dataset analysis |
| Google Gemini | Model not recorded | Private project roadmap (later discarded; not in repository) |

### Usage summary

| Date | Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|---|
| Sep 26 | Planning | Generated a private roadmap breaking the project into phases and explaining embeddings, vector DBs and RAG | None (`ROADMAP.md` kept private, not in repo) | Used only early on to understand the steps involved; I later discarded the roadmap and planned and built the project myself |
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
| Dec 5 | PR review | Ran my teammate's evaluation scripts from PR #6 to check that they work and reproduce the README numbers; reorganized `AI_USAGE.md` into per-person sections (layout only, his rows kept as written) | `AI_USAGE.md` | I decided to merge, asked him to confirm his section, and checked the reorganized file |
| Dec 5 | Documentation | Asked questions to help me recall details for the Datasets section (validation split, repeated rows, assumptions), corrected errors in my draft (the role of the train split, how hashing works), explained my teammate's evaluation outputs, and formatted my notes into the section; added the PathVQA paper citation and source/licence line, checked against the dataset card | `README.md` | Content comes from my notes and answers; the numbers come from our scripts' output; I reviewed the final wording |

### Code written by me

- `my_embeddings.py`: grouping by image hash, PLIP batch embedding, saving vectors and Q/As.
- `store_chromadb.py`: loading embeddings into ChromaDB, skip/upsert logic, test search and formatted output.
- `rag_demo.py`: RAG demo: gathers a test image's true Q/As, embeds it with PLIP, retrieves the 5 most similar train images from ChromaDB, builds the evidence and prompt, and generates a description with Ollama.

All three were written by me with AI help limited to concept explanations, syntax examples and reviewing my code. No AI-generated script was committed to the repository. Pranay later replaced the hardcoded settings in these three scripts with imports from `config.py` (see his section).

## Pranay Dhopate

### Tools

| Tool | Model | Used for |
|---|---|---|
| Claude | Claude Opus 5.5 | Concept explanations, help running the pipeline, git/GitHub help, configuration help, code review and debugging, documentation editing, diagram formatting |

### Usage summary

| Date | Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|---|
| Dec 4 | Concepts | Explained how each file in the repository fits together, how the scripts run on Linux (with `mps` falling back to CPU), and how an NVIDIA GPU can be used | None | Verified concepts and ran the pipeline on my setup with no code changes |
| Dec 4 | Running the pipeline | Diagnosed the Ollama error (`model 'llama3.2' not found` because the local tag is `llama3.2:3b`), helped set up and later remove a local alias, and pointed out configuring the model tag in `.env` | None | Ran `my_embeddings.py`, `store_chromadb.py` and `rag_demo.py 42` myself; confirmed 2,599 train images and matching top-5 results for row 42 |
| Dec 4 | Configuration | Helped me structure settings across `config.py`, `.env.example`, `requirements.txt`, and the README Configuration section (dataset, model, device incl. CUDA, batch size, paths, collection, K, LLM settings and prompt text) | `config.py`, `.env.example`, `my_embeddings.py`, `store_chromadb.py`, `rag_demo.py`, `requirements.txt`, `README.md` | I integrated the config settings and ran the pipeline myself, verifying the same 2,599 vectors and retrieval results |
| Dec 4 | Git / GitHub | Explained worktrees, local vs. pushed commits and how to undo a commit; helped me undo a merge commit while keeping changes, push `Eval_and_LLM` at the starting commit, and fix the `upstream` remote and PR workflow from my fork | None | I ran all git commands and made my own commit and push to open the PR |
| Dec 4 | Code review and debugging: `config.py` | Spotted why `config.py` hit a `KeyError` (`TOP_N`, `TEST_EMB_PATH`, `EVAL_OUT_DIR` missing from `.env`) and explained how shell environment variables override `.env` | `.env.example` | I added the settings to `config.py`, chose their values, and updated `.env` and `.env.example` to fix the error |
| Dec 4 | Code review: `evaluate.py` | Checked output from `evaluate.py` and pointed out that MD5 misses near-copies (0.998 similarity), `config.py` was not used yet, and `eval_output/` needed ignoring | `evaluate.py`, `.gitignore` | I added config imports, `likely_copy`, near-copy CSV/PNG export and run metadata in `evaluate.py`, and added `eval_output/` to `.gitignore` |
| Dec 4 | Configuration: `evaluate.py` | Helped me move `NEAR_COPY_THRESHOLD` and `REVIEW_MIN` out of `evaluate.py` into `.env` and `config.py` | `evaluate.py`, `config.py`, `.env.example` | I moved the settings and verified identical output (858 records, 22 likely copies) |
| Dec 4 | Code review and debugging: `score_retrieval.py` | Fixed two split string literals (`SyntaxError`), helped move `EVAL_K_VALUES` and `MIXED_RATIO` to `.env` and `config.py`, and flagged missing synonyms (lung / pulmonary) and PathVQA system labels | `score_retrieval.py`, `config.py`, `.env.example` | I wrote the scoring logic and verified identical metrics before and after moving the settings |
| Dec 4 | Code review: `score_retrieval.py` keywords | Helped fix the organ-question pattern (`"where is this?"` vs. `"where is this from"`) and review unmatched answers for abdomen/peritoneum, testicle, neural tube/spina bifida/anencephaly, palate and pancreatitis keywords | `score_retrieval.py` | I chose which keywords to add (including pancreatitis) and verified coverage rose from 712 to 732 of 858 test images |
| Dec 4 | Analysis script: `stain_analysis.py` | Helped me structure and check the stain hypothesis test (comparing stain overlap between top-1 hits and misses using Fisher's exact test) | `stain_analysis.py` | I chose the question to test and ran the script myself; result not supported (misses 0.3% vs. hits 2.6%, p = 0.018) |
| Dec 4 | Documentation | Helped organize and refine the Systematic evaluation section of the README (setup, near-copies, metrics, results tables, findings, stain hypothesis, limitations) | `README.md` | All numbers come from my saved metrics files; I caught and corrected a count (15/22 → 14/22) against the data and reviewed the wording |
| Dec 4 | Architecture diagram | Checked my Mermaid diagram in `architecture.md` against the code and added what was missing (config arrow to `rag_demo.py`, the `stain_analysis.py` step, a note that the validation split is unused). The Mermaid diagram did not render in the VS Code Markdown preview (it flashed and disappeared), so Claude refactored it into a plain-text diagram in Markdown, moved it into the README's System Architecture section and deleted `architecture.md` | `README.md`, `architecture.md` (deleted) | I made the original Mermaid diagram and the component descriptions; the descriptions were kept and only the diagram format changed |

### Code written by me

- `evaluate.py`: retrieval evaluation, part 1: groups test rows by image hash, embeds every unique test image with PLIP (cached in `embeddings/test_images.npz`), queries ChromaDB for the top-20 train images, flags likely near-copies of train images, exports near-copy candidates (CSV and side-by-side images) and writes one record per test image plus run metadata to `eval_output/`.
- `score_retrieval.py`: retrieval evaluation, part 2: maps Q/A keywords to body systems and scores the saved records for several k (organ hit/precision/MRR, open-answer recall/MRR, mixed-evidence rate) against exact random baselines, on all images and with likely copies removed.
- `stain_analysis.py`: tests the stain hypothesis by comparing how often top-1 hits and top-1 misses share a stain term with their query (Fisher exact test).

All three were written by me with AI help limited to concept explanations, syntax examples and reviewing my code; the AI help on each is listed in the table above (moving settings to `.env`, fixing syntax errors and the organ-question pattern, and adding keywords). The configuration refactor (`config.py`, `.env.example`) was done side by side with AI. It does not change what the code does; it only makes the settings easier to read and change.
