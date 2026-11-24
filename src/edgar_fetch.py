"""
edgar_fetch.py
--------------
Week 1, Step 1: pull real 10-K / 10-Q filings from SEC EDGAR for our
5 target companies (Apple, Microsoft, Tesla, Nvidia, Amazon).

WHY THIS APPROACH:
SEC EDGAR has no single "give me the filing text" endpoint. It's a
3-step lookup:
  1. Ticker -> CIK (Central Index Key, SEC's internal company ID)
     via a static JSON file SEC publishes.
  2. CIK -> list of that company's filings (forms, dates, accession
     numbers) via the "submissions" API.
  3. Accession number -> the actual filing documents, fetched from
     EDGAR's per-filing folder.

IMPORTANT: SEC requires a descriptive User-Agent header identifying
you (name + email) on every request, or they will rate-limit/block
you. The value is read from the SEC_USER_AGENT environment variable
(put it in a local .env file, which git ignores) so your contact
details never end up in the public repository.
"""

import requests
import time
import os
import sys

from dotenv import load_dotenv

# ---- CONFIG: read from .env (never hardcode contact details in code) ----
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
if not USER_AGENT:
    sys.exit(
        "SEC_USER_AGENT is not set. Create a .env file in the repo root with:\n"
        "  SEC_USER_AGENT=Your Name your.email@example.com"
    )

HEADERS = {"User-Agent": USER_AGENT}

# Our 5 target companies for the project
TARGET_TICKERS = ["AAPL", "MSFT", "TSLA", "NVDA", "AMZN"]

# Filing types we care about for grounding claims against
FORM_TYPES = {"10-K", "10-Q"}

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "filings")


def get_ticker_to_cik_map():
    """
    Step 1: SEC publishes a JSON mapping every ticker to its CIK.
    This file is small (~1MB) and covers the whole market.
    """
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    raw = resp.json()

    # The file is keyed by arbitrary integers, not tickers - reindex it
    ticker_to_cik = {}
    for entry in raw.values():
        ticker = entry["ticker"].upper()
        cik = str(entry["cik_str"]).zfill(10)  # CIKs must be 10 digits, zero-padded
        ticker_to_cik[ticker] = cik
    return ticker_to_cik


def get_recent_filings(cik, form_types=FORM_TYPES, limit=4):
    """
    Step 2: given a CIK, pull its recent filing history and keep only
    the form types we want (10-K, 10-Q), most recent first.
    """
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    filings = []
    for i in range(len(recent["form"])):
        if recent["form"][i] in form_types:
            filings.append({
                "form": recent["form"][i],
                "filingDate": recent["filingDate"][i],
                "accessionNumber": recent["accessionNumber"][i],
                "primaryDocument": recent["primaryDocument"][i],
            })
        if len(filings) >= limit:
            break
    return filings, data.get("name", cik)


def download_filing(cik, filing, company_name):
    """
    Step 3: construct the URL to the actual filing document and save
    it locally. EDGAR filing folders are structured as:
    https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no_dashes}/{primary_doc}
    """
    accession_nodash = filing["accessionNumber"].replace("-", "")
    cik_int = str(int(cik))  # URL path wants the CIK without leading zeros
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik_int}/{accession_nodash}/{filing['primaryDocument']}"
    )

    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()

    safe_name = company_name.replace(" ", "_").replace(",", "").replace(".", "")
    filename = f"{safe_name}_{filing['form']}_{filing['filingDate']}.htm"
    out_path = os.path.join(DATA_DIR, filename)

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(resp.content)

    print(f"  saved: {filename}")
    return out_path


def main():
    print("Building ticker -> CIK map from SEC EDGAR...")
    ticker_map = get_ticker_to_cik_map()

    for ticker in TARGET_TICKERS:
        if ticker not in ticker_map:
            print(f"WARNING: {ticker} not found in SEC ticker map, skipping.")
            continue

        cik = ticker_map[ticker]
        print(f"\n{ticker} (CIK {cik}):")

        filings, company_name = get_recent_filings(cik)
        if not filings:
            print("  No 10-K/10-Q filings found.")
            continue

        for filing in filings:
            try:
                download_filing(cik, filing, company_name)
            except Exception as e:
                print(f"  FAILED to download {filing['form']} {filing['filingDate']}: {e}")

            # SEC asks for max ~10 requests/second; we go much slower to be safe
            time.sleep(0.3)

    print(f"\nDone. Filings saved to: {os.path.abspath(DATA_DIR)}")


if __name__ == "__main__":
    main()
