"""
run_eval.py - compare verdicts with the labels in a label sheet.

Reports (Thakur et al. 2024: report kappa, not only % agreement):
  - n, accuracy with a bootstrap 95% CI, the majority-class baseline,
    accuracy on the non-majority labels, macro-F1 over the classes PRESENT
    in the labels (a class with zero support would cap macro-F1), Cohen's kappa
  - confusion matrix (rows = label, columns = system)
  - accuracy by claim type, and every disagreement
For verdict files produced by src/pipeline.py it scores BOTH the final verdict
(LLM judge + XBRL override) and the LLM judge alone, so D1's effect is visible.
Failed API calls (verdict "ERROR") are excluded and counted, never scored as wrong.

If the labels were produced by an LLM (label_source starts with "llm") the output
says so: those numbers are agreement with LLM labels, not human validation.

Usage: python eval/run_eval.py eval/labels_<call>.csv data/claims/<call>.verdicts[.<judge>].json [--quiet]
"""

import csv
import json
import random
import sys
from collections import Counter, defaultdict

from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

LABELS = ["grounded", "partial", "ungrounded", "contradicted"]


def score(name, gold, results, key, quiet=False):
    ids = [i for i in gold if i in results]
    pairs = [(i, gold[i]["gold_verdict"].strip().lower(), results[i][key]["verdict"]) for i in ids]
    errors = sum(p == "ERROR" for _, _, p in pairs)
    pairs = [x for x in pairs if x[2] != "ERROR"]
    y = [g for _, g, _ in pairs]
    p = [q for _, _, q in pairs]
    hit = [a == b for a, b in zip(y, p)]
    acc = sum(hit) / len(pairs)
    rng = random.Random(0)  # bootstrap 95% CI (2,000 resamples, fixed seed)
    boots = sorted(sum(rng.choice(hit) for _ in hit) / len(hit) for _ in range(2000))
    majority, maj_n = Counter(y).most_common(1)[0]
    present = [l for l in LABELS if l in y]
    minority = [h for h, g in zip(hit, y) if g != majority]
    print(f"\n## {name}")
    print(f"n = {len(pairs)}" + (f" ({errors} failed API calls excluded)" if errors else ""))
    print(f"accuracy  = {acc:.2f}   (95% bootstrap CI {boots[50]:.2f}-{boots[1949]:.2f})")
    print(f"baseline  = {maj_n / len(y):.2f}   (always answering '{majority}')")
    if minority:
        print(f"accuracy on non-'{majority}' labels = {sum(minority)}/{len(minority)} = {sum(minority) / len(minority):.2f}")
    print(f"macro-F1  = {f1_score(y, p, labels=present, average='macro', zero_division=0):.2f}   "
          f"(over the {len(present)} classes present in the labels: {present})")
    print(f"Cohen's κ = {cohen_kappa_score(y, p, labels=LABELS):.2f}")
    if quiet:
        return
    print("Confusion matrix (rows = label, cols = system):")
    print(" " * 14 + "".join(f"{l[:7]:>9}" for l in LABELS))
    for l, row in zip(LABELS, confusion_matrix(y, p, labels=LABELS)):
        print(f"{l:14}" + "".join(f"{x:9d}" for x in row))
    by = defaultdict(list)
    for i, a, b in pairs:
        by[gold[i]["gold_type"].strip().lower() or "?"].append(a == b)
    print("Accuracy by claim type: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(by.items())))
    print("Disagreements:")
    for i, a, b in pairs:
        if a != b:
            print(f"  [{i}] label={a:12} system={b:12} {results[i]['claim'][:85]}")


def main(label_csv, verdicts_json, quiet=False):
    rows = list(csv.DictReader(open(label_csv, encoding="utf-8")))
    gold = {r["claim_id"]: r for r in rows if r["gold_verdict"].strip()}
    if not gold:
        sys.exit("No labelled claims found (fill in the gold_verdict column).")
    bad = {r["gold_verdict"].strip().lower() for r in gold.values()} - set(LABELS)
    if bad:
        sys.exit(f"Unknown labels in CSV: {bad}")
    src = Counter(r.get("label_source", "") or "owner" for r in gold.values())
    n_llm = sum(v for k, v in src.items() if k.startswith("llm"))
    if n_llm:
        print(f"NOTE: {n_llm}/{len(gold)} labels were produced by LLM annotators (not human-validated).")
        print("      These numbers are agreement with LLM labels, not human validation.")
    doc = json.load(open(verdicts_json, encoding="utf-8"))
    results = {r["claim_id"]: r for r in doc["results"]}
    print(f"Labels: {label_csv}  |  verdicts: {verdicts_json}")
    print(f"Label distribution: {dict(Counter(r['gold_verdict'] for r in gold.values()))}")
    has_override = any(r.get("verdict", {}).get("decided_by") == "xbrl" for r in doc["results"])
    if has_override:
        score(f"FINAL verdict (LLM judge {doc['model']} + XBRL override)", gold, results, "verdict", quiet)
        score(f"LLM judge alone ({doc['model']})", gold, results, "judge_verdict", quiet)
    else:
        key = "judge_verdict" if all("judge_verdict" in r for r in doc["results"]) else "verdict"
        score(f"LLM judge alone ({doc['model']})", gold, results, key, quiet)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--quiet" in sys.argv)
