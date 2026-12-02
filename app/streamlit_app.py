"""
GroundedFin dashboard.

Tab 1 - Call playback: simulated live playback of a pre-processed earnings call.
        Claims appear one by one, coloured by verdict; selecting a claim shows the
        filing evidence, the judge's reasoning, and plays the audio from that moment.
Tab 2 - Check a claim: type any claim, choose company / period, run retrieval + judge live.

Run:  streamlit run app/streamlit_app.py
Needs: data/claims/*.verdicts.json (from src/pipeline.py), the Chroma/BM25 indexes,
       and GEMINI_API_KEY for the live tab.
"""

import glob
import json
import os
import sys
import time
from collections import Counter

import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

st.set_page_config(page_title="GroundedFin", layout="wide")

COLORS = {"grounded": "#1a7f37", "partial": "#9a6700", "ungrounded": "#6e7781", "contradicted": "#cf222e",
          "ERROR": "#8250df"}
BG = {"grounded": "#dafbe1", "partial": "#fff8c5", "ungrounded": "#eaeef2", "contradicted": "#ffebe9",
      "ERROR": "#fbefff"}
HELP = {
    "grounded": "the filing explicitly supports the claim",
    "partial": "part supported, part not addressed (incl. claims broader than the filing)",
    "ungrounded": "the filings neither confirm nor refute it (not the same as false)",
    "contradicted": "the filing states something incompatible (incl. wrong period/unit)",
    "ERROR": "the judge API call failed for this claim (no verdict; excluded from evaluation)",
}


def badge(v):
    return (f"<span style='background:{COLORS[v]};color:white;padding:2px 8px;border-radius:4px;"
            f"font-size:0.8em;font-weight:600'>{v.upper()}</span>")


def mmss(s):
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def show_evidence(result):
    v = result["verdict"]
    by = "arithmetic check (XBRL)" if v.get("decided_by") == "xbrl" else f"LLM judge `{v.get('model', '')}`"
    st.markdown(f"{badge(v['verdict'])} &nbsp; decided by **{by}** &nbsp; type *{v.get('claim_type') or '-'}*",
                unsafe_allow_html=True)
    st.caption(HELP[v["verdict"]])
    nc = result.get("numeric_check")
    if nc and nc["status"] in ("match", "mismatch"):
        st.markdown("**Arithmetic check against XBRL facts**")
        st.code("\n".join(nc["trace"]), language=None)
        jv = result.get("judge_verdict")
        if jv and jv["verdict"] != v["verdict"]:
            st.warning(f"The LLM judge said **{jv['verdict']}**; the deterministic check overrides it.")
        if jv:
            v = jv  # show the judge's reasoning and evidence below for transparency
            st.markdown("---\n*The LLM judge's own view:*")
    elif nc and nc.get("reason"):
        st.caption(f"Arithmetic check: not checkable ({nc['reason']}).")
    if not v.get("quote_found", True):
        st.warning("The judge's quote was not found verbatim in the evidence: treat this verdict with caution.")
    st.markdown("**Judge reasoning**")
    st.write(v["reasoning"])
    if v.get("evidence_quote"):
        st.markdown("**Quoted evidence**")
        st.info(v["evidence_quote"])
    st.markdown("**Retrieved filing evidence** (what the judge saw)")
    for e in result["evidence"]:
        cited = " (cited)" if e["id"] == v.get("evidence_id") else ""
        with st.expander(f"{e['ticker']} {e['form']} {e['fiscal_period']} · {e.get('section', '')[:60]}{cited}"):
            st.text(e["text"][:4000])


# ------------------------------------------------------------------ tab 1
def playback_tab():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "claims", "*.verdicts*.json")))
    if not files:
        st.info("No processed calls yet. Run src/transcribe.py, src/claims.py and src/pipeline.py first.")
        return
    names, main = {}, None
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        call = os.path.basename(f).split(".verdicts")[0]
        xbrl = any(r.get("verdict", {}).get("decided_by") == "xbrl" for r in d["results"])
        key = f"{call}  ·  judge: {d['model']}" + ("  + XBRL check (main run)" if xbrl else "  (judge only)")
        names[key] = f
        if xbrl:
            main = key
    keys = sorted(names)
    choice = st.selectbox("Processed call and judge", keys, index=keys.index(main) if main else 0)
    doc = json.load(open(names[choice], encoding="utf-8"))
    results = sorted(doc["results"], key=lambda r: r["start"])

    st.markdown(f"**{doc['ticker']}** · {doc['fiscal_period']} FY{doc['fiscal_year']} · "
                f"checked against: {', '.join(doc['scope'])} · judge `{doc['model']}`")

    c1, c2, c3 = st.columns([1, 1, 2])
    hide_fl = c1.checkbox("Hide forward-looking claims", value=False)
    delay = c2.slider("Playback delay (s)", 0.0, 2.0, 0.6, 0.1)
    if hide_fl:
        results = [r for r in results if not r.get("forward_looking")]

    counts = Counter(r["verdict"]["verdict"] for r in results)
    summary = " &nbsp; ".join(f"{badge(k)} {counts.get(k, 0)}" for k in COLORS)
    st.markdown(f"Summary ({len(results)} claims): {summary}", unsafe_allow_html=True)

    if "shown" not in st.session_state or st.session_state.get("call") != choice:
        st.session_state.shown = len(results)
        st.session_state.call = choice
    if c3.button("▶ Play call (simulated live)"):
        st.session_state.shown = 0
        st.session_state.playing = True

    left, right = st.columns([3, 2])
    with left:
        box = st.container(height=600)
        if st.session_state.get("playing"):
            slots = [box.empty() for _ in results]
            for i, r in enumerate(results):
                v = r["verdict"]["verdict"]
                slots[i].markdown(_row_html(r, v), unsafe_allow_html=True)
                time.sleep(delay)
            st.session_state.playing = False
            st.session_state.shown = len(results)
        else:
            for r in results[: st.session_state.shown]:
                box.markdown(_row_html(r, r["verdict"]["verdict"]), unsafe_allow_html=True)

    with right:
        labels = [f"{mmss(r['start'])} · {r['verdict']['verdict']} · {r['claim'][:70]}" for r in results]
        sel = st.selectbox("Inspect a claim", range(len(results)), format_func=lambda i: labels[i])
        r = results[sel]
        st.markdown(f"**Said at {mmss(r['start'])}:** “{r['sentence']}”")
        st.markdown(f"**Checked claim:** {r['claim']}" + (" *(forward-looking)*" if r.get("forward_looking") else ""))
        audio = os.path.join(ROOT, "data", "audio", doc.get("audio", "tesla_q3_2026_call.mp3"))
        if os.path.exists(audio):
            st.audio(audio, start_time=int(r["start"]))
        show_evidence(r)


def _row_html(r, v):
    fl = " <i>(forward-looking)</i>" if r.get("forward_looking") else ""
    fl += " <b>∑ XBRL</b>" if r["verdict"].get("decided_by") == "xbrl" else ""
    return (f"<div style='background:{BG[v]};border-left:5px solid {COLORS[v]};padding:6px 10px;"
            f"margin:4px 0;border-radius:4px'><code>{mmss(r['start'])}</code> {badge(v)} "
            f"{r['claim']}{fl}</div>")


# ------------------------------------------------------------------ tab 2
def check_tab():
    try:
        from judge import DEFAULT_MODEL, judge
        from numeric_check import check as numeric_check
        from pipeline import combine
        from retrieve import _resources, call_scope, evidence_for_judge, retrieve
        _resources()
    except Exception as e:  # heavy deps / indexes missing (e.g. low-disk laptop)
        st.info("Live checking needs the ML packages (requirements-ml.txt) and the indexes "
                "(python src/index.py). The Call playback tab works without them.")
        st.caption(f"Reason: {type(e).__name__}: {str(e)[:200]}")
        return

    chunks = _resources()[0]
    periods = sorted({(c["ticker"], c["fiscal_year"], c["fiscal_period"]) for c in chunks.values()})
    tickers = sorted({p[0] for p in periods})
    c1, c2 = st.columns(2)
    ticker = c1.selectbox("Company", tickers, index=tickers.index("TSLA") if "TSLA" in tickers else 0)
    opts = [(fy, fp) for t, fy, fp in periods if t == ticker]
    fy, fp = c2.selectbox("Period of the claim", opts, index=len(opts) - 1,
                          format_func=lambda x: f"{x[1]} FY{x[0]}")
    claim = st.text_area("Claim to check",
                         "Tesla's energy generation and storage gross margin was 33.1% in Q3 2026.")
    model = st.text_input("Judge model", DEFAULT_MODEL)
    if st.button("Check claim") and claim.strip():
        try:
            with st.spinner("Retrieving evidence, judging, and running the XBRL arithmetic check..."):
                scope = call_scope(ticker, fy, fp)
                hits = retrieve(claim, ticker=ticker, source_files=scope, k=6)
                ev = evidence_for_judge(hits)
                jv = judge(claim, ev, model=model)
                nc = numeric_check(claim, ticker, fy, fp)
                v = combine(jv, nc)   # same rule as the batch pipeline
        except (Exception, SystemExit) as e:  # missing key (sys.exit), quota 429, network...
            st.error(f"Check failed: {type(e).__name__}: {str(e)[:300]}")
            return
        st.caption(f"Searched: {', '.join(scope)}")
        show_evidence({"verdict": v, "judge_verdict": jv, "numeric_check": nc, "evidence": ev})


# ------------------------------------------------------------------ tab 3
def show_qa(r):
    st.markdown(f"**Q:** {r['question']}")
    st.markdown(f"**Answer** (generator `{r['generator']}`):")
    st.info(r["answer"])
    if r.get("citations_invalid"):
        st.warning(f"The answer cites excerpt ids that were not provided to it: {r['citations_invalid']}")
    if r["refused"]:
        st.success("The generator declined to answer from these filings (no claims to audit).")
        return
    g = r["groundedness"]
    st.markdown(f"**Faithfulness audit** (auditor `{r['auditor']}`): groundedness "
                f"**{g if g is not None else '-'}** = (grounded + ½·partial) / claims · flagged **{len(r['flagged'])}**")
    for i, a in enumerate(r["claims"]):
        v = a["verdict"]["verdict"]
        st.markdown(_row_html({"start": 0, "claim": a["claim"], "verdict": a["verdict"]}, v).replace("<code>00:00</code> ", ""),
                    unsafe_allow_html=True)
        with st.expander(f"Evidence and reasoning for claim {i + 1}"):
            show_evidence(a)


def qa_tab():
    st.caption("Question -> answer from the filings (generator) -> answer split into claims -> each claim audited "
               "(judge + XBRL check). Generator and auditor are from different model families.")
    files = sorted(glob.glob(os.path.join(ROOT, "data", "qa", "bench_*.json")))
    mode = st.radio("Mode", ["Saved benchmark answers", "Ask a new question (live)"], horizontal=True)
    if mode.startswith("Saved"):
        if not files:
            st.info("No saved Q&A results. Run eval/run_qa_eval.py.")
            return
        docs = [json.load(open(f, encoding="utf-8")) for f in files]
        i = st.selectbox("Question", range(len(docs)),
                         format_func=lambda k: f"{docs[k]['ticker']} · {docs[k]['question'][:90]}")
        show_qa(docs[i])
        return
    try:
        from qa import answer_and_audit
        from retrieve import _resources
        chunks = _resources()[0]
    except Exception as e:
        st.info("Live Q&A needs the ML packages, the indexes and API keys. Saved answers work without them.")
        st.caption(f"Reason: {type(e).__name__}: {str(e)[:200]}")
        return
    periods = sorted({(c["ticker"], c["company"], c["fiscal_year"], c["fiscal_period"]) for c in chunks.values()})
    tickers = sorted({p[0] for p in periods})
    c1, c2 = st.columns(2)
    t = c1.selectbox("Company", tickers, key="qa_t")
    opts = [p for p in periods if p[0] == t]
    _, company, fy, fp = c2.selectbox("Period", opts, index=len(opts) - 1, key="qa_p",
                                      format_func=lambda x: f"{x[3]} FY{x[2]}")
    q = st.text_input("Question", "What was total revenue this quarter, and how did it compare with a year ago?")
    if st.button("Answer and audit") and q.strip():
        try:
            with st.spinner("Retrieving, answering, splitting into claims and auditing each claim..."):
                r = answer_and_audit(q, t, company, fy, fp)
        except (Exception, SystemExit) as e:
            st.error(f"Failed: {type(e).__name__}: {str(e)[:300]}")
            return
        show_qa(r)


st.title("GroundedFin")
st.subheader("A Faithfulness-Audited RAG System for Financial Filings Question Answering")
st.caption("Earnings-call claims and LLM answers checked against SEC filings: retrieval-augmented, "
           "LLM-judged, arithmetic-verified, auditable.")
t1, t2, t3 = st.tabs(["Call playback", "Check a claim", "Ask the filings (Q&A audit)"])
with t1:
    playback_tab()
with t2:
    check_tab()
with t3:
    qa_tab()
