"""
retrieval_check.py - Week 1 done-criterion: does retrieval return the right
filing evidence for hand-checked claims?

12 call-style claims about Tesla Q3 FY2026, each with its GOLD evidence:
text chunks found by an exact phrase, plus table rows found by row label.
Any gold chunk in the top-k counts as a hit.

CAVEAT (report this): the claims were written by reading the gold chunks,
so they test retrieval under friendly conditions. Real transcript sentences
will be harder; the owner's hand-labelled set is the real test.

Metrics: hit@1, hit@5, MRR@10, for dense / sparse / hybrid, under three filters:
  call scope        = the call's filing + the previous one (WHAT THE PIPELINE USES;
                      headline number since the 24 Nov review)
  ticker+FY+quarter = the call's filing only (easier; the earlier headline)
  ticker only       = all of the company's filings
Also: whether gold evidence reaches the judge (top-6 hits -> at most 4 evidence items).
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieve import call_scope, evidence_for_judge, retrieve  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CTX = {"ticker": "TSLA", "fiscal_year": "2026", "fiscal_period": "Q3"}

# (claim, phrases that identify gold TEXT chunks, regex for gold TABLE row labels)
CLAIMS = [
    ("Total revenue for the quarter came in at roughly 28 billion dollars, about flat versus last year.",
     ["total revenues of $28.05 billion"], r"^Revenues > Total revenues$"),
    ("We finished the quarter with more than 45 billion dollars in cash and investments.",
     ["$45.45 billion in cash"], None),
    ("Year to date, operating cash flow was nearly 15 billion dollars.",
     ["operating activities were $14.90 billion"], r"Net cash provided by operating activities"),
    ("Regulatory credit revenue fell sharply this quarter, down more than 70 percent.",
     ["regulatory credits revenue decreased $304 million"], r"Automotive regulatory credits$"),
    ("Automotive gross margin improved to 18.5 percent in Q3.",
     ["increased from 17.0% to 18.5%"], None),
    ("Energy storage revenue declined 16 percent year over year this quarter.",
     ["storage revenue decreased $534 million"], r"^Revenues > Energy generation and storage$"),
    ("R&D spending was up almost 70 percent in the quarter.",
     ["expenses increased $1.13 billion, or 69%"], r"Research and development$"),
    ("We still expect capex to be above 20 billion dollars this year.",
     ["capital expenditures to be in excess of $20 billion"], None),
    ("Our total debt outstanding is about 9.3 billion dollars.",
     ["$9.28 billion in aggregate principal"], None),
    ("Through the third quarter we have delivered about 1.32 million vehicles this year.",
     ["delivered approximately 1.32 million"], None),
    ("SG&A rose 29 percent, mostly from stock based compensation tied to the CEO award.",
     ["increased $453 million, or 29%"], None),
    ("Net income attributable to shareholders was 787 million dollars this quarter.",
     ["common stockholders was $787 million"], r"Net income attributable to common stockholders$"),
]


def gold_ids(chunks, phrases, row_re):
    ids = set()
    for c in chunks:
        if not all(c.get(k) == v for k, v in CTX.items()):
            continue
        if c["chunk_type"] == "text" and any(p in c["body"] for p in phrases):
            ids.add(c["id"])
        if row_re and c["chunk_type"] == "table_row":
            label = c["body"].split(". ", 1)[-1].split(":")[0]
            if re.search(row_re, label):
                ids.add(c["id"])
    return ids


def main():
    chunks = [json.loads(l) for l in open(os.path.join(ROOT, "data", "chunks", "chunks.jsonl"), encoding="utf-8")]
    golds = [gold_ids(chunks, p, r) for _, p, r in CLAIMS]
    for (claim, _, _), g in zip(CLAIMS, golds):
        assert g, f"no gold found for: {claim}"

    scope = call_scope(CTX["ticker"], CTX["fiscal_year"], CTX["fiscal_period"])
    filters = {"call scope (pipeline)": {"ticker": "TSLA", "source_files": scope},
               "ticker+FY+quarter": CTX,
               "ticker only": {"ticker": "TSLA"}}
    results, per_claim, judge_reach = {}, {}, 0
    for fname, filt in filters.items():
        for mode in ("dense", "sparse", "hybrid"):
            h1 = h5 = mrr = 0.0
            for i, ((claim, _, _), g) in enumerate(zip(CLAIMS, golds)):
                hits = retrieve(claim, k=10, mode=mode, **filt)
                ranks = [r for r, h in enumerate(hits, 1) if h["id"] in g]
                first = ranks[0] if ranks else None
                h1 += first == 1
                h5 += bool(first and first <= 5)
                mrr += 1 / first if first else 0
                if mode == "hybrid" and fname.startswith("call scope"):
                    per_claim[i] = (first, hits[0])
                    ev = evidence_for_judge(hits[:6])
                    ev_ids = {e["id"] for e in ev}
                    gold_parents = {c["parent_id"] for c in chunks if c["id"] in g and c.get("parent_id")}
                    reached = bool(ev_ids & g) or any(h["id"] in ev_ids and h.get("parent_id") in gold_parents
                                                      for h in hits[:6])
                    judge_reach += reached
            n = len(CLAIMS)
            results[(fname, mode)] = (h1 / n, h5 / n, mrr / n)

    print(f"{len(CLAIMS)} claims, Tesla 10-Q Q3 FY2026 (call scope = {scope})\n")
    print(f"{'filter':24} {'mode':8} {'hit@1':>6} {'hit@5':>6} {'MRR@10':>7}")
    for (fname, mode), (a, b, c) in results.items():
        print(f"{fname:24} {mode:8} {a:6.2f} {b:6.2f} {c:7.2f}")
    print(f"\nGold evidence reaches the judge (pipeline setting): {judge_reach}/{len(CLAIMS)}")
    summary = {"n": len(CLAIMS), "judge_reach": judge_reach,
               "results": [{"filter": f, "mode": m, "hit1": round(a, 3), "hit5": round(b, 3), "mrr10": round(c, 3)}
                           for (f, m), (a, b, c) in results.items()]}
    json.dump(summary, open(os.path.join(ROOT, "eval", "retrieval_results.json"), "w", encoding="utf-8"), indent=1)

    print("\nHybrid + call scope, per claim (rank of first gold chunk; top-1 hit):")
    for i, (claim, _, _) in enumerate(CLAIMS):
        first, top = per_claim[i]
        mark = "OK " if first == 1 else ("~  " if first else "XX ")
        print(f"{mark}rank={first}  {claim[:70]}")
        if first != 1:
            print(f"      top-1 was [{top['chunk_type']}, {top['fiscal_period']} FY{top['fiscal_year']}] {top['body'][:130]}")


if __name__ == "__main__":
    main()
