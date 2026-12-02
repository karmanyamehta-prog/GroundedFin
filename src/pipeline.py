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
from numeric_check import check as numeric_check
from retrieve import call_scope, evidence_for_judge, retrieve


def combine(judge_v, nc):
    """Owner decision (24 Nov 2026): a definite arithmetic result (match /
    mismatch against XBRL facts) overrides the LLM judge; otherwise the judge decides."""
    if nc["status"] not in ("match", "mismatch"):
        return {**judge_v, "decided_by": "judge"}  # may be ERROR: shown as such, excluded from eval
    ok = nc["status"] == "match"
    extra = nc.get("unverified_qualifier")
    verdict = ("partial" if extra else "grounded") if ok else "contradicted"
    return {"verdict": verdict, "score": (0.5 if extra else 1.0) if ok else 0.0,
            "claim_type": "numeric", "decided_by": "xbrl", "model": "xbrl-arithmetic",
            "evidence_id": None, "evidence_quote": "", "quote_found": True,
            "reasoning": ("Deterministic check against XBRL facts in the filings: "
                          + (("the claimed figures match the computed values" +
                              (f", but '{extra}' cannot be confirmed from the figures (partial, Rule A)." if extra else "."))
                             if ok else "the claimed figures differ from the computed values.")
                          + " LLM judge said: " + judge_v["verdict"] + ".")}


def run(claims_doc, k=6, model=DEFAULT_MODEL, max_evidence=4):
    scope = call_scope(claims_doc["ticker"], claims_doc["fiscal_year"], claims_doc["fiscal_period"])
    out = []
    for c in claims_doc["claims"]:
        hits = retrieve(c["claim"], ticker=claims_doc["ticker"], source_files=scope, k=k)
        ev = evidence_for_judge(hits, max_items=max_evidence)
        try:
            jv = judge(c["claim"], ev, model=model)
        except Exception as e:  # quota / network: record, never invent a verdict
            jv = {"verdict": "ERROR", "score": 0.0, "claim_type": "", "reasoning": f"{type(e).__name__}: {str(e)[:300]}",
                  "evidence_quote": "", "evidence_id": None, "quote_found": False, "model": model}
        if c.get("forward_looking"):
            nc = {"status": "not_checkable", "reason": "forward-looking (guidance cannot be checked against filed results)",
                  "trace": [], "spec": None, "computed": None}
        else:
            try:
                nc = numeric_check(c["claim"], claims_doc["ticker"], claims_doc["fiscal_year"], claims_doc["fiscal_period"])
            except Exception as e:
                nc = {"status": "not_checkable", "reason": f"spec step failed: {type(e).__name__}", "trace": [],
                      "spec": None, "computed": None}
        v = combine(jv, nc)
        out.append({**c, "evidence": ev, "verdict": v, "judge_verdict": jv, "numeric_check": nc,
                    "retrieved": [{"id": h["id"], "chunk_type": h["chunk_type"],
                                   "fiscal_period": h["fiscal_period"], "rrf": h["rrf"]} for h in hits]})
        flag = f" (xbrl {nc['status']}; judge said {jv['verdict']})" if v["decided_by"] == "xbrl" else ""
        print(f"[{c['start']:6.0f}s] {v['verdict']:12} {c['claim'][:80]}{flag}", flush=True)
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
