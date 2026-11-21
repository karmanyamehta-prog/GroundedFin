"""
pipeline.py - end to end: claims file -> retrieval -> judge -> verdicts.

For each claim: hybrid retrieval restricted to the call's filing plus the
previous one (call_scope), table rows expanded to their parent tables, then
the LLM judge. Results are written next to the claims file as *.verdicts.json
and are what the Streamlit app plays back.

Usage: python src/pipeline.py data/claims/<file>.json [--k 6] [--model gemini/...]
"""

import argparse
import json
import os
from collections import Counter

from judge import DEFAULT_MODEL, judge
from retrieve import call_scope, evidence_for_judge, retrieve


def run(claims_doc, k=6, model=DEFAULT_MODEL, max_evidence=4):
    scope = call_scope(claims_doc["ticker"], claims_doc["fiscal_year"], claims_doc["fiscal_period"])
    out = []
    for c in claims_doc["claims"]:
        hits = retrieve(c["claim"], ticker=claims_doc["ticker"], source_files=scope, k=k)
        ev = evidence_for_judge(hits, max_items=max_evidence)
        v = judge(c["claim"], ev, model=model)
        out.append({**c, "evidence": ev, "verdict": v,
                    "retrieved": [{"id": h["id"], "chunk_type": h["chunk_type"],
                                   "fiscal_period": h["fiscal_period"], "rrf": h["rrf"]} for h in hits]})
        print(f"[{c['start']:6.0f}s] {v['verdict']:12} {v['score']:.2f}  {c['claim'][:90]}")
    return {"scope": scope, "model": model, **{k2: claims_doc[k2] for k2 in ("ticker", "fiscal_year", "fiscal_period")},
            "results": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    doc = json.load(open(a.claims, encoding="utf-8"))
    res = run(doc, a.k, a.model)
    out = a.claims.replace(".json", ".verdicts.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n", dict(Counter(r["verdict"]["verdict"] for r in res["results"])), "->", out)
