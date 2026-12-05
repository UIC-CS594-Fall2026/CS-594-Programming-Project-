"""Stain hypothesis check: does PLIP match on stain rather than organ?

Run after evaluate.py:
    python stain_analysis.py
"""
from math import comb
import json
import os
import re

from config import EVAL_OUT_DIR, QAS_FILE
from score_retrieval import normalize, extract_systems

RECORDS_PATH = os.path.join(EVAL_OUT_DIR, "retrieval_records.jsonl")
OUT_PATH = os.path.join(EVAL_OUT_DIR, "stain_analysis.json")

STAIN_KEYWORDS = {
    "trichrome": ["trichrome"],
    "pas": ["pas", "periodic acid schiff"],
    "immunohistochemistry": ["immunohistochemistry", "immunohistochemical",
                             "immunostain", "immunostaining", "immunoperoxidase"],
    "silver": ["silver"],
    "acid_fast": ["acid fast", "ziehl neelsen"],
}
STAIN_PATTERNS = []
for stain, words in STAIN_KEYWORDS.items():
    for w in words:
        STAIN_PATTERNS.append((re.compile(rf"\b{re.escape(w)}\b"), stain))


def extract_stains(qas):
    """Stains mentioned in [row, question, answer] triples; same rules as extract_systems."""
    found = set()
    for _, q, a in qas:
        norm_a = normalize(a)
        if norm_a == "no":
            continue
        text = normalize(q) if norm_a == "yes" else f"{normalize(q)} {norm_a}"
        for pattern, stain in STAIN_PATTERNS:
            if pattern.search(text):
                found.add(stain)
    return found


def fisher_two_sided(a, b, c, d):
    """Two-sided Fisher exact test for the 2x2 table [[a, b], [c, d]]."""
    row1, col1, n = a + b, a + c, a + b + c + d
    def p(x):
        return comb(col1, x) * comb(n - col1, row1 - x) / comb(n, row1)
    p_obs = p(a)
    lo, hi = max(0, row1 + col1 - n), min(row1, col1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p_obs * (1 + 1e-9)))


def rate(num, den):
    return num / den if den else 0.0


def analyse(records, train_systems, train_stains):
    groups = {"hit": [0, 0], "miss": [0, 0], "miss_match_has_system": [0, 0]}  # [shared, total]
    stained_queries = {"hit": [0, 0], "miss": [0, 0]}
    random_share = []
    stained_train = [s for s in train_stains.values() if s]
    for rec in records:
        q_sys = extract_systems(rec["test_qas"])
        if not q_sys:
            continue
        q_stains = extract_stains(rec["test_qas"])
        top = rec["retrieved"][0]["train_hash"]
        hit = bool(q_sys & train_systems[top])
        shared = bool(q_stains & train_stains[top])
        g = "hit" if hit else "miss"
        groups[g][0] += shared
        groups[g][1] += 1
        if not hit and train_systems[top]:
            groups["miss_match_has_system"][0] += shared
            groups["miss_match_has_system"][1] += 1
        if q_stains:
            stained_queries[g][0] += shared
            stained_queries[g][1] += 1
        # random baseline: chance a uniformly random train image shares a stain with this query
        n_share = 0
        if q_stains:
            for s in stained_train:
                if q_stains & s:
                    n_share += 1
        random_share.append(n_share / len(train_stains))

    h, m = groups["hit"], groups["miss"]
    return {
        "queries_with_system": h[1] + m[1],
        "top1_hits": h[1],
        "top1_misses": m[1],
        "share_stain_rate_hits": round(rate(*h), 4),
        "share_stain_rate_misses": round(rate(*m), 4),
        "share_stain_counts_hits": h[0],
        "share_stain_counts_misses": m[0],
        "share_stain_rate_misses_where_match_has_system": round(rate(*groups["miss_match_has_system"]), 4),
        "misses_where_match_has_system": groups["miss_match_has_system"][1],
        "fisher_p_hits_vs_misses": fisher_two_sided(m[0], m[1] - m[0], h[0], h[1] - h[0]),
        "stained_queries_hits": stained_queries["hit"][1],
        "stained_queries_misses": stained_queries["miss"][1],
        "share_stain_rate_stained_queries_hits": round(rate(*stained_queries["hit"]), 4),
        "share_stain_rate_stained_queries_misses": round(rate(*stained_queries["miss"]), 4),
        "random_share_stain_rate": round(sum(random_share) / len(random_share), 4),
    }


def main():
    with open(QAS_FILE) as f:
        train_qas = json.load(f)
    records = [json.loads(line) for line in open(RECORDS_PATH) if line.strip()]

    train_systems = {h: extract_systems(q) for h, q in train_qas.items()}
    train_stains = {h: extract_stains(q) for h, q in train_qas.items()}
    test_stained = sum(1 for r in records if extract_stains(r["test_qas"]))
    print(f"Stain mentioned in {test_stained}/{len(records)} test and "
          f"{sum(1 for s in train_stains.values() if s)}/{len(train_stains)} train images")

    out = {"test_images_with_stain": test_stained,
           "train_images_with_stain": sum(1 for s in train_stains.values() if s)}
    no_copies = [r for r in records if not r.get("likely_copy", False)]
    for name, subset in (("all_images", records), ("likely_copies_removed", no_copies)):
        res = analyse(subset, train_systems, train_stains)
        out[name] = res
        print(f"\n=== {name} ===")
        print(f"query and top-1 share a stain: misses {res['share_stain_rate_misses']:.1%} "
              f"({res['share_stain_counts_misses']}/{res['top1_misses']}) vs hits "
              f"{res['share_stain_rate_hits']:.1%} ({res['share_stain_counts_hits']}/{res['top1_hits']}), "
              f"Fisher p = {res['fisher_p_hits_vs_misses']:.3g}; random pair {res['random_share_stain_rate']:.1%}")
        print(f"  misses where the match has a (different) system: "
              f"{res['share_stain_rate_misses_where_match_has_system']:.1%} of {res['misses_where_match_has_system']}")
        print(f"  queries that mention a stain: top-1 shares it in "
              f"{res['share_stain_rate_stained_queries_misses']:.1%} of {res['stained_queries_misses']} misses vs "
              f"{res['share_stain_rate_stained_queries_hits']:.1%} of {res['stained_queries_hits']} hits")

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
