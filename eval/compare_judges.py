"""
compare_judges.py - run another judge model on EXACTLY the same claims and
evidence as an existing verdicts file, so only the judge changes.

Writes <verdicts>.<model-slug>.json and prints judge-vs-judge agreement
(% and Cohen's kappa) plus the disagreements. This is NOT accuracy: two
judges can agree and both be wrong. Accuracy needs the owner's labels
(eval/run_eval.py works on any of these verdict files).

Usage: python eval/compare_judges.py data/claims/<call>.verdicts.json MODEL [MODEL ...]
"""

import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from judge import judge  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

LABELS = ["grounded", "partial", "ungrounded", "contradicted"]


def rejudge(base, model):
    out = {**base, "model": model, "results": []}
    for i, r in enumerate(base["results"]):
        try:
            v = judge(r["claim"], r["evidence"], model=model)
        except Exception as e:  # free tiers fail sometimes: record, do not invent
            v = {"verdict": "ERROR", "score": 0.0, "claim_type": "", "reasoning": str(e)[:300],
                 "evidence_quote": "", "evidence_id": None, "quote_found": False, "model": model}
        out["results"].append({**r, "verdict": v, "judge_verdict": v})
        print(f"  {i + 1:2d}/{len(base['results'])} {v['verdict']:12} {r['claim'][:70]}", flush=True)
    return out


def compare(a, b, name_a, name_b):
    jv = lambda r: r.get("judge_verdict", r["verdict"])  # compare LLM judges, not the XBRL-combined verdict
    pairs = [(jv(x)["verdict"], jv(y)["verdict"]) for x, y in zip(a["results"], b["results"])
             if "ERROR" not in (x["verdict"]["verdict"], y["verdict"]["verdict"])]
    if not pairs:
        print("no comparable pairs")
        return
    ya, yb = zip(*pairs)
    agree = sum(p == q for p, q in pairs) / len(pairs)
    print(f"\n{name_a} vs {name_b}: n={len(pairs)}  agreement={agree:.2f}  "
          f"kappa={cohen_kappa_score(ya, yb, labels=LABELS):.2f}")
    print(f"  {name_a}: {dict(Counter(ya))}")
    print(f"  {name_b}: {dict(Counter(yb))}")
    for x, y in zip(a["results"], b["results"]):
        if jv(x)["verdict"] != jv(y)["verdict"]:
            print(f"  - {jv(x)['verdict']:12} vs {jv(y)['verdict']:12} {x['claim'][:80]}")


if __name__ == "__main__":
    base_path, models = sys.argv[1], sys.argv[2:]
    base = json.load(open(base_path, encoding="utf-8"))
    for m in models:
        slug = re.sub(r"[^a-z0-9.]+", "-", m.lower()).strip("-")
        out_path = base_path.replace(".verdicts.json", f".verdicts.{slug}.json")
        print(f"== {m} -> {out_path}")
        res = rejudge(base, m)
        json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        n_err = sum(r["verdict"]["verdict"] == "ERROR" for r in res["results"])
        if n_err:
            print(f"  {n_err} calls failed (recorded as ERROR, excluded from agreement)")
        compare(base, res, base["model"], m)
