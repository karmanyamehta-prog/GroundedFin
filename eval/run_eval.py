"""
run_eval.py - compare judge verdicts with hand labels.

Reports (Thakur et al. 2024: report kappa, not only % agreement):
  - n labelled, accuracy, macro-F1, Cohen's kappa
  - confusion matrix (rows = your label, columns = judge)
  - breakdown by your claim type (numeric / temporal / qualitative)
  - every disagreement, for failure analysis

Usage: python eval/run_eval.py eval/labels_<call>.csv data/claims/<call>.verdicts.json
"""

import csv
import json
import sys
from collections import defaultdict

from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

LABELS = ["grounded", "partial", "ungrounded", "contradicted"]


def main(label_csv, verdicts_json):
    gold = {r["claim_id"]: r for r in csv.DictReader(open(label_csv, encoding="utf-8"))
            if r["gold_verdict"].strip()}
    pred = {r["claim_id"]: r for r in json.load(open(verdicts_json, encoding="utf-8"))["results"]}
    ids = [i for i in gold if i in pred]
    if not ids:
        sys.exit("No labelled claims found (fill in the gold_verdict column).")
    y = [gold[i]["gold_verdict"].strip().lower() for i in ids]
    p = [pred[i]["verdict"]["verdict"] for i in ids]
    bad = set(y) - set(LABELS)
    if bad:
        sys.exit(f"Unknown labels in CSV: {bad}")

    acc = sum(a == b for a, b in zip(y, p)) / len(ids)
    print(f"Model: {json.load(open(verdicts_json))['model']}")
    print(f"n = {len(ids)} labelled claims")
    print(f"accuracy  = {acc:.2f}")
    print(f"macro-F1  = {f1_score(y, p, labels=LABELS, average='macro', zero_division=0):.2f}")
    print(f"Cohen's κ = {cohen_kappa_score(y, p, labels=LABELS):.2f}")

    print("\nConfusion matrix (rows = your label, cols = judge):")
    cm = confusion_matrix(y, p, labels=LABELS)
    print(" " * 14 + "".join(f"{l[:7]:>9}" for l in LABELS))
    for l, row in zip(LABELS, cm):
        print(f"{l:14}" + "".join(f"{x:9d}" for x in row))

    by = defaultdict(list)
    for i, a, b in zip(ids, y, p):
        by[gold[i]["gold_type"].strip().lower() or "?"].append(a == b)
    print("\nAccuracy by claim type:")
    for t, v in sorted(by.items()):
        print(f"  {t:12} {sum(v)}/{len(v)} = {sum(v) / len(v):.2f}")

    print("\nDisagreements:")
    for i, a, b in zip(ids, y, p):
        if a != b:
            print(f"  [{i}] you={a} judge={b}: {pred[i]['claim'][:110]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
