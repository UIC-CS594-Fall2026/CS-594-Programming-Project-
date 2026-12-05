"""Retrieval evaluation, part 2: compute retrieval metrics from saved records.

Run after evaluate.py:
    python score_retrieval.py
"""
from collections import Counter
from math import comb
import json
import os
import re

from config import EVAL_OUT_DIR, QAS_FILE, EVAL_K_VALUES, MIXED_RATIO

RECORDS_PATH = os.path.join(EVAL_OUT_DIR, "retrieval_records.jsonl")
METRICS_PATH = os.path.join(EVAL_OUT_DIR, "retrieval_metrics.json")
K_VALUES = EVAL_K_VALUES

BINARY_ANSWERS = {"yes", "no"}

# ---------------------------------------------------------------------------
# Keyword -> canonical body system
# ---------------------------------------------------------------------------
# Includes PathVQA's own system labels (cardiovascular, hepatobiliary, ...).
# Left out on purpose: "artery", "vein", "vessel", "blood". They show up in
# images of almost every organ ("central vein" in liver, "red blood cells"),
# so they would tag many images with a wrong extra system.
SYSTEM_KEYWORDS = {
    "respiratory": [
        "respiratory", "lung", "lungs", "pulmonary", "bronchus", "bronchi",
        "bronchial", "bronchiole", "bronchioles", "pleura", "pleural",
        "trachea", "alveoli", "alveolar",
    ],
    "cardiovascular": [
        "cardiovascular", "heart", "cardiac", "myocardium", "myocardial",
        "pericardium", "pericardial", "endocardium", "aorta", "aortic", "coronary",
    ],
    "gastrointestinal": [
        "gastrointestinal", "gi tract", "stomach", "gastric", "esophagus",
        "esophageal", "colon", "colonic", "intestine", "intestines", "intestinal",
        "small bowel", "bowel", "duodenum", "jejunum", "ileum", "appendix",
        "rectum", "rectal",
    ],
    "hepatobiliary": [
        "hepatobiliary", "liver", "hepatic", "gallbladder", "biliary", "bile duct",
    ],
    "pancreas": [
        "pancreas", "pancreatic", "pancreatitis",
    ],
    "urinary": [
        "urinary", "kidney", "kidneys", "renal", "bladder", "ureter", "urethra",
        "glomerulus", "glomeruli", "glomerular",
    ],
    "male_genital": [
        "male genital", "male reproductive", "prostate", "testis", "testes",
        "testicular", "testicle", "testicles", "penis", "scrotum",
    ],
    "female_genital": [
        "female genital", "female reproductive", "ovary", "ovaries", "ovarian",
        "uterus", "uterine", "cervix", "endometrium", "endometrial",
        "fallopian tube", "placenta", "vagina", "vulva",
    ],
    "breast": [
        "breast", "breasts", "mammary",
    ],
    "nervous": [
        "nervous", "central nervous system", "cns", "brain", "cerebral",
        "cerebrum", "cerebellum", "cerebellar", "meninges", "meningeal",
        "spinal cord", "nerve", "nerves",
        "anencephaly", "neural tube defect", "spina bifida",
    ],
    "hematologic": [
        "hematologic", "hematopoietic", "lymphoid", "spleen", "splenic",
        "lymph node", "lymph nodes", "thymus", "bone marrow",
    ],
    "skin": [
        "skin", "epidermis", "dermis", "cutaneous",
    ],
    "musculoskeletal": [
        "musculoskeletal", "bone", "bones", "cartilage", "muscle", "muscles",
        "skeletal muscle", "joint", "joints", "extremities",
    ],
    "endocrine": [
        "endocrine", "thyroid", "parathyroid", "adrenal", "pituitary",
    ],
    "oral": [
        "oral", "oral cavity", "mouth", "tongue", "salivary gland", "teeth",
        "tooth", "gingiva", "lip", "palate", "cleft palate",
    ],
    "eye": [
        "eye", "retina", "ocular", "cornea",
    ],
    # PathVQA uses "abdomen" as its own answer to "where is this?"
    "abdomen": [
        "abdomen", "abdominal cavity", "peritoneum", "peritoneal", "peritonitis",
        "retroperitoneal", "retroperitoneum", "omentum", "mesentery",
    ],
}

# Flatten to (keyword, system), longest keyword first, so "bone marrow" is
# matched (and removed from the text) before "bone" can match it.
KEYWORD_TO_SYSTEM = []
for system, words in SYSTEM_KEYWORDS.items():
    for word in words:
        KEYWORD_TO_SYSTEM.append((word, system))
KEYWORD_TO_SYSTEM.sort(key=lambda pair: len(pair[0]), reverse=True)

KEYWORD_PATTERNS = []
for word, system in KEYWORD_TO_SYSTEM:
    KEYWORD_PATTERNS.append((re.compile(rf"\b{re.escape(word)}\b"), system))

# Questions whose answer is usually an organ/system; used only for the
# "unmatched answers" report that helps extend the keyword list.
ORGAN_QUESTION_PATTERN = re.compile(r"^(where is this|what is present|what does this image show)")


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def systems_in_text(text):
    """Return the set of systems mentioned in already-normalized text."""
    found = set()
    for pattern, system in KEYWORD_PATTERNS:
        if pattern.search(text):
            found.add(system)
            text = pattern.sub(" ", text)   # stop shorter keywords re-matching the same words
    return found


def extract_systems(qas):
    """Systems mentioned in a list of [row, question, answer] triples.

    Open answers: look at question + answer.
    'yes' answers: look at the question only (e.g. "is this from the lung? yes").
    'no' answers: skipped (they mention organs the image does NOT show).
    """
    found = set()
    for _, q, a in qas:
        norm_a = normalize(a)
        if norm_a == "no":
            continue
        if norm_a == "yes":
            text = normalize(q)
        else:
            text = f"{normalize(q)} {norm_a}"
        found |= systems_in_text(text)
    return found


def extract_open_answers(qas):
    """Normalized non-binary ground-truth answers."""
    answers = set()
    for _, _, a in qas:
        norm_a = normalize(a)
        if norm_a and norm_a not in BINARY_ANSWERS:
            answers.add(norm_a)
    return answers


# ---------------------------------------------------------------------------
# Random-retrieval baselines (exact expected values)
# N = train images, m = train images that count as relevant for this query
# ---------------------------------------------------------------------------
def random_hit_at_k(N, m, k):
    """P(at least one relevant image among k drawn without replacement)."""
    return 1.0 - comb(N - m, k) / comb(N, k)


def random_precision_at_k(N, m):
    """Expected fraction of relevant images among the k drawn."""
    return m / N


def random_mrr_at_k(N, m, k):
    """Expected reciprocal rank of the first relevant image (0 if none in top k)."""
    total = 0.0
    for r in range(1, k + 1):
        none_before = comb(N - m, r - 1) / comb(N, r - 1)
        hit_here = m / (N - r + 1)
        total += (1.0 / r) * none_before * hit_here
    return total


def mean(values):
    if not values:
        return 0.0
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


# ---------------------------------------------------------------------------
# Scoring one subset of records
# ---------------------------------------------------------------------------
def score_subset(records, ks, train_systems, train_open_text, answer_match_sets, N):
    results = {}
    for k in ks:
        sims = []
        organ_hits, organ_precisions, organ_rr = [], [], []
        base_organ_hits, base_organ_precisions, base_organ_rr = [], [], []
        ans_hits, ans_rr = [], []
        base_ans_hits, base_ans_rr = [], []
        mixed_count = 0

        for rec in records:
            top_k = rec["retrieved"][:k]

            sim_total = 0.0
            for item in top_k:
                sim_total += item["similarity"]
            sims.append(sim_total / len(top_k))

            neighbor_systems = []
            for item in top_k:
                neighbor_systems.append(train_systems.get(item["train_hash"], set()))

            # 1. Organ/system match
            gt_systems = rec["_systems"]
            if gt_systems:
                matches = 0
                first_rank = None
                for rank, n_sys in enumerate(neighbor_systems, start=1):
                    if gt_systems & n_sys:
                        matches += 1
                        if first_rank is None:
                            first_rank = rank
                organ_hits.append(1.0 if first_rank else 0.0)
                organ_precisions.append(matches / k)
                organ_rr.append(1.0 / first_rank if first_rank else 0.0)

                m = rec["_organ_m"]   # train images sharing a system with this test image
                base_organ_hits.append(random_hit_at_k(N, m, k))
                base_organ_precisions.append(random_precision_at_k(N, m))
                base_organ_rr.append(random_mrr_at_k(N, m, k))

            # 2. Open-answer recall and MRR
            gt_answers = rec["_answers"]
            if gt_answers:
                first_rank = None
                for rank, item in enumerate(top_k, start=1):
                    corpus = train_open_text.get(item["train_hash"], "")
                    for ans in gt_answers:
                        if answer_match_sets[ans]["pattern"].search(corpus):
                            first_rank = rank
                            break
                    if first_rank is not None:
                        break
                ans_hits.append(1.0 if first_rank else 0.0)
                ans_rr.append(1.0 / first_rank if first_rank else 0.0)

                matching_train = set()
                for ans in gt_answers:
                    matching_train |= answer_match_sets[ans]["train_hashes"]
                m = len(matching_train)
                base_ans_hits.append(random_hit_at_k(N, m, k))
                base_ans_rr.append(random_mrr_at_k(N, m, k))

            # 3. Mixed evidence: top-k neighbours split across systems
            if k >= 2:
                counts = Counter()
                for n_sys in neighbor_systems:
                    for s in n_sys:
                        counts[s] += 1
                if len(counts) >= 2:
                    top_two = counts.most_common(2)
                    if top_two[1][1] >= max(1, top_two[0][1] * MIXED_RATIO):
                        mixed_count += 1

        results[str(k)] = {
            "mean_similarity": round(mean(sims), 4),
            "organ_eval_images": len(organ_hits),
            "organ_hit_rate": round(mean(organ_hits), 4),
            "organ_hit_rate_random": round(mean(base_organ_hits), 4),
            "organ_precision": round(mean(organ_precisions), 4),
            "organ_precision_random": round(mean(base_organ_precisions), 4),
            "organ_mrr": round(mean(organ_rr), 4),
            "organ_mrr_random": round(mean(base_organ_rr), 4),
            "answer_eval_images": len(ans_hits),
            "answer_recall": round(mean(ans_hits), 4),
            "answer_recall_random": round(mean(base_ans_hits), 4),
            "answer_mrr": round(mean(ans_rr), 4),
            "answer_mrr_random": round(mean(base_ans_rr), 4),
            "mixed_evidence_rate": round(mixed_count / len(records), 4) if k >= 2 else None,
        }
    return results


def print_table(title, n_images, results):
    print(f"\n=== {title} ({n_images} test images) ===")
    header = (f"{'k':>3} | {'MeanSim':>7} | {'OrganHit':>8} {'(rand)':>7} | "
              f"{'OrganPrec':>9} {'(rand)':>7} | {'OrganMRR':>8} | "
              f"{'AnsRecall':>9} {'(rand)':>7} | {'AnsMRR':>6} | {'Mixed':>6}")
    print(header)
    print("-" * len(header))
    for k, r in results.items():
        mixed = "-" if r["mixed_evidence_rate"] is None else f"{r['mixed_evidence_rate']:.1%}"
        print(f"{k:>3} | {r['mean_similarity']:>7.3f} | "
              f"{r['organ_hit_rate']:>8.1%} {r['organ_hit_rate_random']:>7.1%} | "
              f"{r['organ_precision']:>9.1%} {r['organ_precision_random']:>7.1%} | "
              f"{r['organ_mrr']:>8.3f} | "
              f"{r['answer_recall']:>9.1%} {r['answer_recall_random']:>7.1%} | "
              f"{r['answer_mrr']:>6.3f} | {mixed:>6}")


def main():
    if not os.path.exists(RECORDS_PATH):
        raise FileNotFoundError(f"Missing {RECORDS_PATH}; run evaluate.py first.")
    if not os.path.exists(QAS_FILE):
        raise FileNotFoundError(f"Missing {QAS_FILE}; run my_embeddings.py first.")

    with open(QAS_FILE) as f:
        train_qas = json.load(f)

    records = []
    with open(RECORDS_PATH) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {RECORDS_PATH}")

    max_retrieved = min(len(r["retrieved"]) for r in records)
    ks = [k for k in K_VALUES if k <= max_retrieved]

    # --- train side, computed once ---
    train_systems = {}
    train_open_text = {}
    for train_hash, qas in train_qas.items():
        train_systems[train_hash] = extract_systems(qas)
        pieces = []
        for _, q, a in qas:
            if normalize(a) != "no":
                pieces.append(f"{normalize(q)} {normalize(a)}")
        train_open_text[train_hash] = " ".join(pieces)
    N = len(train_qas)

    # --- test side, computed once ---
    unmatched = Counter()
    for rec in records:
        rec["_systems"] = extract_systems(rec["test_qas"])
        rec["_answers"] = extract_open_answers(rec["test_qas"])
        if not rec["_systems"]:
            for _, q, a in rec["test_qas"]:
                if ORGAN_QUESTION_PATTERN.match(normalize(q)):
                    unmatched[normalize(a)] += 1

    # For each test image: how many train images share at least one system (for the baseline)
    for rec in records:
        m = 0
        if rec["_systems"]:
            for systems in train_systems.values():
                if rec["_systems"] & systems:
                    m += 1
        rec["_organ_m"] = m

    # For each distinct ground-truth answer: its regex and the train images containing it
    answer_match_sets = {}
    for rec in records:
        for ans in rec["_answers"]:
            if ans in answer_match_sets:
                continue
            pattern = re.compile(rf"\b{re.escape(ans)}\b")
            hits = set()
            for train_hash, corpus in train_open_text.items():
                if pattern.search(corpus):
                    hits.add(train_hash)
            answer_match_sets[ans] = {"pattern": pattern, "train_hashes": hits}

    # --- coverage report ---
    test_with_system = 0
    system_counts = Counter()
    for rec in records:
        if rec["_systems"]:
            test_with_system += 1
        for s in rec["_systems"]:
            system_counts[s] += 1
    train_with_system = 0
    for s in train_systems.values():
        if s:
            train_with_system += 1

    print(f"Loaded {len(records)} test records, {N} train images")
    print(f"System found for {test_with_system}/{len(records)} test images "
          f"and {train_with_system}/{N} train images")
    print("Test images per system: " +
          ", ".join(f"{s} {c}" for s, c in system_counts.most_common()))
    if unmatched:
        print("Most common organ-question answers with no system (consider adding):")
        for ans, c in unmatched.most_common(15):
            print(f"  {c:>4}  {ans}")

    # --- score both subsets ---
    no_copies = [r for r in records if not r.get("likely_copy", False)]
    all_results = score_subset(records, ks, train_systems, train_open_text,
                               answer_match_sets, N)
    clean_results = score_subset(no_copies, ks, train_systems, train_open_text,
                                 answer_match_sets, N)

    print_table("All test images", len(records), all_results)
    print_table("Likely copies removed", len(no_copies), clean_results)

    query_times = [r["query_seconds"] for r in records]
    summary = {
        "total_test_images": len(records),
        "likely_copies_count": len(records) - len(no_copies),
        "train_images": N,
        "test_images_with_system": test_with_system,
        "train_images_with_system": train_with_system,
        "test_images_per_system": dict(system_counts.most_common()),
        "unmatched_organ_answers": dict(unmatched.most_common(30)),
        "mean_query_ms": round(mean(query_times) * 1000.0, 3),
        "query_time_note": "batch average from evaluate.py; first batch includes start-up cost",
        "baseline_note": "random = expected value of k train images drawn uniformly without replacement",
        "mixed_ratio": MIXED_RATIO,
        "all_images": all_results,
        "likely_copies_removed": clean_results,
    }

    os.makedirs(EVAL_OUT_DIR, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()