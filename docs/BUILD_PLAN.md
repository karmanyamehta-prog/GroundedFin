# Build Plan (4 weeks, solo)

Rule: finish each week's goal before starting the next. Extras go in only once the core pipeline runs end to end.

## Week 1: RAG foundation
- Fetch filings (EDGAR script), inspect real files.
- `parse_filing.py`: strip HTML, keep tables, tag each chunk with company, form, fiscal period, section.
- Chunk, embed, load into Chroma.
- **Done when:** a typed claim returns the correct source chunk for at least 10 hand-checked claims.

## Week 2: Judge + transcription
- `judge.py`: claim + chunks -> JSON verdict (temp 0).
- Start the hand-labeled set (target 100+ claims, mix of numeric / temporal / qualitative).
- Whisper on one call; split into sentence-level claims.
- **Done when:** manual claim -> verdict works end to end; one call transcribes cleanly.

## Week 3: Wire + UI
- Pipe transcript claims through retrieval and judge automatically.
- Streamlit playback: claims colored by verdict, evidence panel, summary bar.
- **Done when:** press play, one full call runs through.

## Week 4: Evaluation + report
- Run all companies; compare judge to your labels (agreement rate, per-claim-type breakdown, failure analysis).
- Test one alternative judge on the same labeled set.
- Write report: architecture, method, limitations, results.
- Polish the demo.

## Stretch (only after Week 3 works)
1. DeBERTa-MNLI second grounding method + disagreement analysis.
2. Publish the labeled set as a small benchmark (this is the research-worthy piece, if the track ever requires a paper).
3. More companies / quarters.
4. FastAPI wrapper and Docker for a "production-ready" story.

## Risks to watch
- Numeric/temporal claims (main risk).
- Disk space for PyTorch and Whisper.
- API cost: cache judge outputs to disk so reruns are free.
