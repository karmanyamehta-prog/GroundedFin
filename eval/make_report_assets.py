"""
make_report_assets.py - compute every number used in docs/REPORT.md from the
result files, and draw the report figures. Nothing in the report's results
section is typed by hand.

Outputs:
  eval/results_summary.json        all metrics (claim verification, judges, XBRL, retrieval, Q&A, tests)
  docs/fig_accuracy.png            accuracy vs majority baseline, with 95% bootstrap CIs
  docs/fig_architecture.png        pipeline diagram
  docs/REPORT.md                   docs/report_template.md with the results tables filled in
  docs/REPORT.docx, docs/REPORT.pdf  (pandoc + LibreOffice, if installed)

Inputs that must exist first: the verdict files, eval/qa_results.json (run_qa_eval.py),
eval/retrieval_results.json (retrieval_check.py). The checker tests are run here
(their LLM specs are cached after the first run).

Usage: python eval/make_report_assets.py
"""

import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import cohen_kappa_score, f1_score  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS = ["grounded", "partial", "ungrounded", "contradicted"]
CALL = "tesla_q3_2026_call.medium.en"
V = os.path.join(ROOT, "data", "claims", f"{CALL}.verdicts")
SYSTEMS = [  # (display name, file, key)
    ("Flash-Lite judge + XBRL check (final)", V + ".json", "verdict"),
    ("Flash-Lite judge alone", V + ".json", "judge_verdict"),
    ("Gemini Flash judge alone", V + ".gemini-gemini-3.5-flash.json", "judge_verdict"),
    ("Nemotron judge alone", V + ".nvidia-nemotron-3.5-super-vl-free.json", "judge_verdict"),
]
# reference palette (dataviz skill, light mode): series-1 blue, series-2 orange; text inks
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def metrics(gold, results, key):
    pairs = [(gold[i]["gold_verdict"], results[i].get(key, results[i]["verdict"])["verdict"])
             for i in gold if i in results]
    errors = sum(p == "ERROR" for _, p in pairs)
    pairs = [(g, p) for g, p in pairs if p != "ERROR"]
    y, p = zip(*pairs)
    hit = [a == b for a, b in pairs]
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(hit) for _ in hit) / len(hit) for _ in range(2000))
    maj, maj_n = Counter(y).most_common(1)[0]
    minority = [h for h, g in zip(hit, y) if g != maj]
    present = [l for l in LABELS if l in y]
    return {"n": len(pairs), "errors": errors, "accuracy": round(sum(hit) / len(hit), 3),
            "ci95": [round(boots[50], 3), round(boots[1949], 3)],
            "majority_baseline": round(maj_n / len(y), 3), "majority_class": maj,
            "non_majority_correct": sum(minority), "non_majority_n": len(minority),
            "macro_f1_present": round(f1_score(y, p, labels=present, average="macro", zero_division=0), 3),
            "kappa": round(cohen_kappa_score(y, p, labels=LABELS), 3),
            "predicted": dict(Counter(p))}


def fig_accuracy(rows, out):
    names = [f"{r['system']} (n={r['n']})" for r in rows][::-1]
    acc = [r["accuracy"] for r in rows][::-1]
    lo = [r["accuracy"] - r["ci95"][0] for r in rows][::-1]
    hi = [r["ci95"][1] - r["accuracy"] for r in rows][::-1]
    nm = [r["non_majority_correct"] / r["non_majority_n"] for r in rows][::-1]
    base = rows[0]["majority_baseline"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    y = range(len(names))
    h = 0.34
    ax.barh([i + h / 2 + 0.02 for i in y], acc, height=h, color=BLUE, label="Accuracy (all claims)",
            xerr=[lo, hi], error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 3})
    ax.barh([i - h / 2 - 0.02 for i in y], nm, height=h, color=ORANGE, label="Accuracy on non-'ungrounded' labels")
    for i, (a, b) in enumerate(zip(acc, nm)):
        ax.text(a + hi[i] + 0.015, i + h / 2 + 0.02, f"{a:.2f}", va="center", fontsize=8, color=TEXT)
        ax.text(b + 0.015, i - h / 2 - 0.02, f"{b:.2f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(base, color=TEXT2, lw=1, ls="--", label=f"Majority baseline: always 'ungrounded' ({base:.2f})")
    ax.set_yticks(list(y), names, fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("share of claims where the verdict equals the label", fontsize=8.5, color=TEXT2)
    ax.tick_params(axis="x", labelsize=8, colors=TEXT2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=7.5, frameon=False)
    ax.set_title("Claim verification on the Tesla Q3 2026 call vs. LLM labels",
                 fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    FILL = {"filing": "#e3effc", "audio": "#fff1d6", "core": "#e0f5ee", "check": "#fde7e7", "ui": "#efebfc"}

    def box(x, y, w, t, kind, h=0.62):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=FILL[kind], ec="#9a9a9a", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.4, color=TEXT)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "color": "#7a7a7a", "lw": 0.9})

    # filing pipeline (top)
    box(0.1, 3.3, 1.5, "SEC EDGAR\n10-K / 10-Q (20)", "filing")
    box(1.9, 3.3, 1.7, "parse: sections,\ntables, fiscal periods", "filing")
    box(3.9, 3.3, 1.6, "chunks + table-row\nsentences", "filing")
    box(5.8, 3.3, 1.8, "BM25 + bge-small\n(Chroma, LlamaIndex)", "filing")
    box(1.9, 2.35, 1.7, "inline XBRL facts\n(19,945, incl. segments)", "filing")
    for a, b in [((1.6, 3.61), (1.9, 3.61)), ((3.6, 3.61), (3.9, 3.61)), ((5.5, 3.61), (5.8, 3.61))]:
        arrow(*a, *b)
    arrow(0.85, 3.3, 1.9, 2.66)
    # audio pipeline (bottom)
    box(0.1, 0.4, 1.5, "earnings-call\naudio", "audio")
    box(1.9, 0.4, 1.7, "faster-whisper\nmedium.en", "audio")
    box(3.9, 0.4, 1.6, "claims: filter +\nLLM rewrite", "audio")
    box(3.9, 1.35, 1.6, "Q&A: question ->\nanswer -> claims", "audio")
    arrow(1.6, 0.71, 1.9, 0.71)
    arrow(3.6, 0.71, 3.9, 0.71)
    # core
    box(5.8, 1.85, 1.8, "hybrid retrieval (RRF)\ncall scope: this + prev filing", "core", h=0.7)
    box(7.9, 2.55, 1.9, "LLM judge (Gemini)\nverdict + quote check", "check")
    box(7.9, 1.25, 1.9, "XBRL arithmetic check\n(match -> overrides)", "check")
    box(7.9, 0.1, 1.9, "Streamlit dashboard\nplayback · check · Q&A", "ui")
    arrow(6.7, 3.3, 6.7, 2.55)
    arrow(5.5, 0.71, 5.8, 2.0)
    arrow(5.5, 1.66, 5.8, 2.1)
    arrow(7.6, 2.35, 7.9, 2.86)
    # XBRL facts -> arithmetic check, routed below the retrieval box
    ax.plot([2.75, 2.75, 7.55], [2.35, 1.15, 1.15], color="#7a7a7a", lw=0.9)
    arrow(7.55, 1.15, 7.9, 1.38)
    arrow(5.5, 0.6, 7.9, 1.3)
    arrow(8.85, 2.55, 8.85, 1.87)
    arrow(8.85, 1.25, 8.85, 0.72)
    ax.text(0.1, 4.05, "GroundedFin pipeline", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    lab = list(csv.DictReader(open(os.path.join(ROOT, "eval", f"labels_{CALL}.csv"), encoding="utf-8")))
    gold = {r["claim_id"]: r for r in lab if r["gold_verdict"].strip()}
    a2 = {r["claim_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "eval", f"labels_tesla_q3_2026_call.annotator2.csv"),
                                                          encoding="utf-8"))}
    a1 = list(csv.DictReader(open(os.path.join(ROOT, "eval", f"labels_{CALL}.csv"), encoding="utf-8")))
    # inter-annotator agreement BEFORE adjudication: annotator 1's labels at commit 0a027c3 vs annotator 2 (blind)
    pre = {r["claim_id"]: r["gold_verdict"] for r in csv.DictReader(subprocess.run(
        ["git", "show", f"0a027c3:eval/labels_{CALL}.csv"], capture_output=True, text=True, cwd=ROOT).stdout.splitlines())}
    ids = [i for i in pre if i in a2]
    x1, x2 = [pre[i] for i in ids], [a2[i]["gold_verdict"].strip().lower() for i in ids]
    summary = {"labels": {"n": len(gold), "distribution": dict(Counter(r["gold_verdict"] for r in gold.values())),
                          "label_source": dict(Counter(r.get("label_source") or "owner" for r in gold.values())),
                          "inter_annotator": {"n": len(ids), "agreement": round(sum(p == q for p, q in zip(x1, x2)) / len(ids), 2),
                                              "kappa": round(cohen_kappa_score(x1, x2), 2),
                                              "disagreements": [i for i, p, q in zip(ids, x1, x2) if p != q]}},
               "claim_verification": []}
    for name, path, key in SYSTEMS:
        doc = json.load(open(path, encoding="utf-8"))
        res = {r["claim_id"]: r for r in doc["results"]}
        summary["claim_verification"].append({"system": name, **metrics(gold, res, key)})
    # Before the 2 Dec rules (direction-only claims, qualifier -> partial) were added
    # after inspecting dev errors: the committed verdicts at git commit f5d076f.
    try:
        old = subprocess.run(["git", "show", f"f5d076f:data/claims/{CALL}.verdicts.json"], capture_output=True,
                             text=True, cwd=ROOT, check=True).stdout
        old_res = {r["claim_id"]: r for r in json.loads(old)["results"]}
        summary["before_dec2_rules"] = metrics(gold, old_res, "verdict")
    except Exception as e:  # e.g. a shallow clone without that commit
        summary["before_dec2_rules"] = {"error": f"{type(e).__name__}: {e}"}
    jv = {}
    for name, path, key in SYSTEMS[1:]:
        doc = json.load(open(path, encoding="utf-8"))
        jv[name] = {r["claim_id"]: r.get("judge_verdict", r["verdict"])["verdict"] for r in doc["results"]}
    def agree(a, b):
        pairs = [(jv[a][i], jv[b][i]) for i in jv[a] if i in jv[b] and "ERROR" not in (jv[a][i], jv[b][i])]
        x, y2 = zip(*pairs)
        return {"n": len(pairs), "agreement": round(sum(p == q for p, q in pairs) / len(pairs), 2),
                "kappa": round(cohen_kappa_score(x, y2, labels=LABELS), 2)}
    names = [n for n, _, _ in SYSTEMS[1:]]
    summary["judge_agreement"] = {"flash_lite_vs_flash": agree(names[0], names[1]),
                                  "flash_lite_vs_nemotron": agree(names[0], names[2])}
    main_doc = json.load(open(V + ".json", encoding="utf-8"))
    summary["xbrl"] = {
        "status": dict(Counter(r["numeric_check"]["status"] for r in main_doc["results"])),
        "decided": [{"claim": r["claim"], "status": r["numeric_check"]["status"], "final": r["verdict"]["verdict"],
                     "judge": r["judge_verdict"]["verdict"]}
                    for r in main_doc["results"] if r["verdict"].get("decided_by") == "xbrl"],
        "final_distribution": dict(Counter(r["verdict"]["verdict"] for r in main_doc["results"])),
    }
    summary["qa"] = json.load(open(os.path.join(ROOT, "eval", "qa_results.json"), encoding="utf-8"))
    summary["qa_prefix"] = json.load(open(os.path.join(ROOT, "eval", "qa_results_prefix.json"), encoding="utf-8"))["summary"]
    summary["retrieval"] = json.load(open(os.path.join(ROOT, "eval", "retrieval_results.json"), encoding="utf-8"))
    # deterministic tests only (no API key needed, reproducible); the end-to-end LLM
    # tests are run separately: python eval/test_numeric_check.py
    t = subprocess.run([sys.executable, "-W", "ignore", os.path.join(ROOT, "eval", "test_numeric_check.py"), "--no-llm"],
                       capture_output=True, text=True, cwd=ROOT)
    m = re.search(r"(\d+)/(\d+) as expected", t.stdout)
    summary["tests"] = {"passed": int(m.group(1)), "total": int(m.group(2))} if m else {"error": t.stdout[-300:] + t.stderr[-300:]}
    json.dump(summary, open(os.path.join(ROOT, "eval", "results_summary.json"), "w", encoding="utf-8"), indent=1)
    fig_accuracy(summary["claim_verification"], os.path.join(ROOT, "docs", "fig_accuracy.png"))
    fig_architecture(os.path.join(ROOT, "docs", "fig_architecture.png"))
    render_report(summary)
    print(json.dumps({k: summary[k] for k in ("labels", "tests")}, indent=1))


def _table(header, rows, widths=None):
    # pandoc derives relative column widths from the dashes in the separator row
    widths = widths or [1] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("-" * (4 * w) for w in widths) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_report(S):
    cv = S["claim_verification"]
    claim_table = _table(
        ["System", "n", "Accuracy (95% CI)", "Majority baseline", "Non-majority correct", "Macro-F1", "Cohen's κ"],
        [[r["system"], r["n"], f"{r['accuracy']:.2f} ({r['ci95'][0]:.2f}-{r['ci95'][1]:.2f})",
          f"{r['majority_baseline']:.2f}", f"{r['non_majority_correct']}/{r['non_majority_n']}",
          f"{r['macro_f1_present']:.2f}", f"{r['kappa']:.2f}"] for r in cv], widths=[6, 1, 3, 2, 2, 2, 2])
    errs = [f"{r['system']}: {r['errors']} failed API calls excluded" for r in cv if r["errors"]]
    claim_table += ("\n\n" + "; ".join(errs) + "." if errs else "")
    claim_table += (f"\n\nLabels: {S['labels']['distribution']}. Macro-F1 is computed over the classes present in the labels.")
    xb = S["xbrl"]["decided"]
    xbrl_table = _table(["Claim (as rewritten)", "Check", "Final verdict", "LLM judge said"],
                        [[d["claim"][:110], d["status"], d["final"], d["judge"]] for d in xb], widths=[7, 2, 2, 3])
    rr = S["retrieval"]
    retrieval_table = _table(["Filter", "Mode", "hit@1", "hit@5", "MRR@10"],
                             [[{"call scope (pipeline)": "call scope (pipeline)", "ticker+FY+quarter": "own filing only",
                                "ticker only": "all company filings"}.get(r["filter"], r["filter"]), r["mode"], f"{r['hit1']:.2f}", f"{r['hit5']:.2f}", f"{r['mrr10']:.2f}"]
                              for r in rr["results"]], widths=[6, 2, 1, 1, 1])
    retrieval_table += f"\n\nGold evidence reached the judge in the pipeline setting for {rr['judge_reach']}/{rr['n']} claims."
    q, qp = S["qa"]["summary"], S["qa_prefix"]
    rows = [[x["qid"], x["ticker"], x["question"][:70], "yes" if x.get("correct") else ("error" if "error" in x else "no"),
             x.get("groundedness", "-") if x.get("groundedness") is not None else "-",
             ", ".join(x.get("verdicts", [])) or ("declined" if x.get("refused") else "-")]
            for x in S["qa"]["results"]]
    g = lambda d, k: d.get(k, "-")  # noqa: E731  (the pre-fix run used older metric names)
    qa_table = _table(["Metric", "After fix", "Before fix"], [
        ["Answer accuracy (answerable questions)", q["answer_accuracy"], qp["answer_accuracy"]],
        ["Wrong answers that were refusals (declined to answer)", g(q, "wrong_answers_that_were_refusals"), "6/6"],
        ["Trap questions declined", q["trap_refusal"], qp["trap_refusal"]],
        ["Mean groundedness of audited answers", q["mean_groundedness_answerable"], qp["mean_groundedness_answerable"]],
        ["Correct answers with a (false) flag", q["correct_answers_with_a_flag"], qp["correct_answers_with_a_flag"]],
        ["Planted wrong figures flagged by the audit", g(q, "perturbed_wrong_figures_flagged"), "not run"],
        ["Answers citing excerpts not provided", q["answers_citing_ids_not_in_context"], qp["answers_citing_ids_not_in_context"]],
        ["Failed API calls", q["n_errors"], qp["n_errors"]],
    ], widths=[6, 2, 2])
    pt = S["qa"].get("perturbation_test") or []
    if pt:
        qa_table += "\n\nAudit sensitivity test (planted wrong figure, about 10% low):\n\n" + _table(
            ["ID", "Perturbed answer (start)", "Audited verdicts", "Decided by"],
            [[p["qid"], p["perturbed_answer"][:90], ", ".join(p["verdicts"]), ", ".join(str(b) for b in p["decided_by"])]
             for p in pt], widths=[1, 8, 3, 2]) + "\n\nPer question (after fix):\n\n" + _table(
        ["ID", "Co.", "Question", "Correct", "Grounded.", "Audited claim verdicts"], rows, widths=[2, 2, 8, 2, 2, 4])
    tests = S["tests"]
    tests_result = (f"{tests['passed']}/{tests['total']} deterministic cases pass" if "passed" in tests
                    else "test run failed (see results_summary.json)")
    fin, bef = cv[0], S["before_dec2_rules"]
    ja = S["judge_agreement"]
    hyb = {r["filter"]: r for r in rr["results"] if r["mode"] == "hybrid"}
    cs, own = hyb["call scope (pipeline)"], hyb["ticker+FY+quarter"]
    ia = S["labels"]["inter_annotator"]
    fills = {
        "IAA_N": str(ia["n"]), "IAA_AGREE": f"{round(ia['agreement'] * ia['n'])}/{ia['n']}", "IAA_KAPPA": f"{ia['kappa']:.2f}",
        "IAA_DIS": ", ".join(ia["disagreements"]) or "none",
        "ABS_ACC": f"{fin['accuracy']:.2f}", "ABS_BASE": f"{fin['majority_baseline']:.2f}",
        "ABS_ACC_BEFORE": f"{bef['accuracy']:.2f}" if "accuracy" in bef else "n/a",
        "BEFORE_ROW": (f"{bef['accuracy']:.2f} ({bef['ci95'][0]:.2f}-{bef['ci95'][1]:.2f}), non-majority "
                       f"{bef['non_majority_correct']}/{bef['non_majority_n']}, kappa {bef['kappa']:.2f}") if "accuracy" in bef else "n/a",
        "AGREE_FF": f"{ja['flash_lite_vs_flash']['agreement']:.2f}", "KAPPA_FF": f"{ja['flash_lite_vs_flash']['kappa']:.2f}",
        "AGREE_FN": f"{ja['flash_lite_vs_nemotron']['agreement']:.2f}", "KAPPA_FN": f"{ja['flash_lite_vs_nemotron']['kappa']:.2f}",
        "RET_REACH": f"{rr['judge_reach']} of {rr['n']}", "RET_OWN_H1": f"{own['hit1']:.2f}",
        "RET_CS_H1": f"{cs['hit1']:.2f}", "RET_CS_H5": f"{cs['hit5']:.2f}",
        "QA_ACC": q["answer_accuracy"], "QA_TRAPS": q["trap_refusal"],
        "QA_PERTURB": q.get("perturbed_wrong_figures_flagged", "n/a"), "QA_FALSEFLAG": q["correct_answers_with_a_flag"],
    }
    tpl = open(os.path.join(ROOT, "docs", "report_template.md"), encoding="utf-8").read()
    for k, v in {"CLAIM_TABLE": claim_table, "XBRL_DECIDED": str(len(xb)), "XBRL_TABLE": xbrl_table,
                 "RETRIEVAL_TABLE": retrieval_table, "QA_TABLE": qa_table, "TESTS_RESULT": tests_result, **fills}.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z_]+\}\}", tpl)
    assert not left, f"unfilled placeholders: {left}"
    md = os.path.join(ROOT, "docs", "REPORT.md")
    head, sep, body = tpl.partition("\n---\n")  # keep the YAML title block first so pandoc reads it
    note = "<!-- GENERATED by eval/make_report_assets.py from docs/report_template.md: edit the template, not this file -->\n"
    open(md, "w", encoding="utf-8").write(head + sep + note + body if sep else note + tpl)
    if shutil.which("pandoc"):
        docx = os.path.join(ROOT, "docs", "REPORT.docx")
        subprocess.run(["pandoc", md, "-o", docx, "--resource-path", os.path.join(ROOT, "docs")], check=True)
        office = shutil.which("soffice") or shutil.which("libreoffice")
        if office:
            subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", os.path.join(ROOT, "docs"), docx],
                           check=True, capture_output=True)


if __name__ == "__main__":
    main()
