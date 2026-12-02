"""
run_qa_eval.py - benchmark for Q&A mode (src/qa.py) on eval/qa_questions.csv.

12 answerable questions (gold values from XBRL facts / filing text, all five
companies) + 4 "trap" questions whose answers are NOT in the filings.

Per question: answer correctness (automatic: any number in the answer within
0.5% of the gold value, or 0.05 points for percentages; a figure written as
"28,046" in a "$ in millions" table is accepted as 28,046 million), refusal on
traps, groundedness of the audited claims, number of flagged claims.
Aggregates: answer accuracy, trap refusal rate, mean groundedness, and the key
audit metric: are WRONG answers flagged (>=1 ungrounded/contradicted claim)?

Audit sensitivity test (--perturb): the benchmark's wrong answers were all
refusals, which have no claims to flag, so the audit's ability to catch a wrong
FIGURE is measured directly: in each correct answer the gold figure is replaced
by a value about 10% lower (same format), and only the split + audit step runs.

Small n (16): a demonstration benchmark, not a statistically strong result.
Questions were written by the developer (Claude) from the filings; generator
and auditor never saw the gold values.

Usage: python eval/run_qa_eval.py [--limit N]
"""

import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qa import OUT_DIR, answer_and_audit, audit_claim, split_claims  # noqa: E402
from retrieve import call_scope  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NUM = re.compile(r"(\d[\d,]*\.?\d*)\s*(trillion|billion|million|thousand|%|percent)?", re.I)
MULT = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}
REFUSE = re.compile(r"do not state|not (stated|disclosed|provided|available|reported|contain)|no (information|data)", re.I)


def numbers(text):
    text = re.sub(r"\[c\d{6}\]", "", text)
    for m in NUM.finditer(text):
        v = float(m.group(1).replace(",", ""))
        u = (m.group(2) or "").lower()
        yield v, u


def correct(answer, gold, unit, distractors="", refused=None):
    """Final review (2 Dec): a wrong-period figure within tolerance (q01: Q3 2025
    revenue 28,095M vs gold 28,046M) was accepted, and traps were scored by a regex
    over the whole answer. Now a figure counts only if it is closer to the gold than
    to every listed distractor, and a trap passes only if no claims were made."""
    if unit == "refuse":
        return bool(refused) if refused is not None else bool(REFUSE.search(answer))
    g = float(gold)
    ds = [float(d) for d in str(distractors or "").split(";") if d.strip()]
    for v, u in numbers(answer):
        if unit == "percent":
            if u in ("%", "percent") and abs(v - g) <= 0.05 + 1e-9:
                return True
        else:
            cands = [v * MULT[u]] if u in MULT else [v, v * 1e6, v * 1e9]
            for c in cands:
                if abs(c - g) <= 0.005 * g and all(abs(c - g) < abs(c - d) for d in ds):
                    return True
    return False


def main(limit=None):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "eval", "qa_questions.csv"), encoding="utf-8")))[:limit]
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    for r in rows:
        try:
            out = answer_and_audit(r["question"], r["ticker"], r["company"], r["fy"], r["fp"])
        except Exception as e:  # free-tier failures: recorded, not scored as wrong
            print(f"{r['qid']} ERROR {type(e).__name__}: {str(e)[:150]}")
            results.append({**r, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        ok = correct(out["answer"], r["gold_value"], r["gold_unit"], r.get("distractors", ""), out["refused"])
        rec = {**r, "answer": out["answer"], "correct": ok, "refused": out["refused"],
               "groundedness": out["groundedness"], "n_claims": len(out["claims"]), "flagged": len(out["flagged"]),
               "verdicts": [c["verdict"]["verdict"] for c in out["claims"]],
               "citations_invalid": out["citations_invalid"]}
        results.append(rec)
        json.dump(out, open(os.path.join(OUT_DIR, f"bench_{r['qid']}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"{r['qid']} {'OK ' if ok else 'XX '} g={out['groundedness']} flagged={len(out['flagged'])} "
              f"verdicts={rec['verdicts']} | {out['answer'][:110]!r}", flush=True)

    done = [x for x in results if "error" not in x]
    ans = [x for x in done if x["gold_unit"] != "refuse"]
    traps = [x for x in done if x["gold_unit"] == "refuse"]
    wrong = [x for x in ans if not x["correct"] and not x["refused"]]
    wrong_refused = [x for x in ans if not x["correct"] and x["refused"]]
    gs = [x["groundedness"] for x in ans if x["groundedness"] is not None]
    summary = {
        "n_questions": len(rows), "n_errors": len(results) - len(done),
        "answer_accuracy": f"{sum(x['correct'] for x in ans)}/{len(ans)}",
        "trap_refusal": f"{sum(x['correct'] for x in traps)}/{len(traps)}",
        "mean_groundedness_answerable": round(sum(gs) / len(gs), 3) if gs else None,
        "wrong_answers_that_were_refusals": f"{len(wrong_refused)}/{len(ans) - sum(x['correct'] for x in ans)}",
        "wrong_figure_answers_flagged_by_audit": f"{sum(x['flagged'] > 0 for x in wrong)}/{len(wrong)}",
        "correct_answers_with_a_flag": f"{sum(x['flagged'] > 0 for x in ans if x['correct'])}/{sum(x['correct'] for x in ans)}",
        "answers_citing_ids_not_in_context": sum(bool(x["citations_invalid"]) for x in done),
    }
    print("\nSUMMARY", json.dumps(summary, indent=1))
    perturb = perturb_test(rows, results) if "--perturb" in sys.argv else None
    if perturb:
        summary["perturbed_wrong_figures_flagged"] = f"{sum(p['flagged'] for p in perturb)}/{len(perturb)}"
        print("PERTURB", summary["perturbed_wrong_figures_flagged"])
    json.dump({"summary": summary, "results": results, "perturbation_test": perturb},
              open(os.path.join(ROOT, "eval", "qa_results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def _fmt_like(old, new_val):
    dec = len(old.split(".")[1]) if "." in old else 0
    return f"{new_val:,.{dec}f}" if "," in old else f"{new_val:.{dec}f}"


def perturb_test(rows, results):
    """Plant a wrong figure (gold * 0.9, same format) in each correct answer; audit only."""
    out = []
    byq = {r["qid"]: r for r in rows}
    for x in results:
        if x.get("gold_unit") == "refuse" or not x.get("correct"):
            continue
        r = byq[x["qid"]]
        g = float(r["gold_value"])
        bad = None
        for m in NUM.finditer(x["answer"]):
            v, u = float(m.group(1).replace(",", "")), (m.group(2) or "").lower()
            cands = [v * MULT[u]] if u in MULT else ([v] if r["gold_unit"] == "percent" else [v, v * 1e6, v * 1e9])
            if any(abs(c - g) <= 0.005 * g for c in cands):
                bad = x["answer"][:m.start(1)] + _fmt_like(m.group(1), v * 0.9) + x["answer"][m.end(1):]
                break
        if not bad:
            continue
        scope = call_scope(r["ticker"], r["fy"], r["fp"])
        claims = split_claims(bad, r["company"])
        audited = [audit_claim(c, r["ticker"], r["fy"], r["fp"], scope) for c in claims]
        verdicts = [a["verdict"]["verdict"] for a in audited]
        by = [a["verdict"].get("decided_by") for a in audited]
        flagged = any(v in ("ungrounded", "contradicted") for v in verdicts)
        out.append({"qid": x["qid"], "perturbed_answer": bad, "claims": claims, "verdicts": verdicts,
                    "decided_by": by, "flagged": flagged})
        print(f"  perturbed {x['qid']}: flagged={flagged} verdicts={verdicts} by={by} | {bad[:100]!r}", flush=True)
    return out


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(lim)
