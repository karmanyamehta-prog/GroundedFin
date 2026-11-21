# GroundedFin — Week 1

Faithfulness-audited RAG for financial filings QA + earnings-call grounding.

## Week 1 goal
Get real SEC filings for our 5 companies (AAPL, MSFT, TSLA, NVDA, AMZN)
downloaded and chunked, and confirm basic retrieval works: given a
claim, can we pull back the right source chunk?

## Setup

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1: Pull filings from SEC EDGAR

Before running, create a `.env` file in the repo root (copy `.env.example`)
with your real name and email. SEC requires this User-Agent on every request
and blocks generic ones. `.env` is git-ignored, so your email never reaches GitHub.

```
SEC_USER_AGENT=Your Name your.email@example.com
```

```bash
python src/edgar_fetch.py
```

**What to check when this finishes:**
- `data/filings/` should have ~4 files per company (mix of 10-K and
  10-Q) — so ~20 `.htm` files total.
- Open 2-3 of them in a browser. They're raw SEC HTML — messy, with
  tables, legal boilerplate, and inline styling. This is normal.
  **Don't be surprised it looks ugly** — cleaning this up is the next
  script, not a sign anything's broken.

**If it fails:**
- `WARNING: X not found in SEC ticker map` — ticker map fetch worked
  but that specific ticker didn't match; tell me the exact ticker you
  used and I'll help debug.
- Connection/timeout errors — SEC occasionally rate-limits; the script
  already sleeps between requests, but if it happens, wait a minute
  and rerun.
- If literally nothing downloads and you get an auth-style error on
  the very first request, double check the `USER_AGENT` string isn't
  empty.

## Next (not yet built — Week 1, Step 2)
Once filings are downloading cleanly, next we write `parse_filing.py`
to strip the HTML down to clean text and split it into chunks ready
for embedding. Don't start that yet — confirm Step 1 works first and
come back.
