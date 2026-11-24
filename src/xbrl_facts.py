"""
xbrl_facts.py - extract every tagged number (inline XBRL) from the downloaded
filings into one fact table: data/xbrl/facts.jsonl

Each fact: ticker, source_file, form, fiscal_year, fiscal_period, concept,
value (scaled, signed, float), unit, decimals, start/end (duration) or
instant, dims (segment/axis members; empty = consolidated company total).

WHY inline XBRL from our own filings (owner decision D1, 24 Nov 2026):
it includes SEGMENT facts (e.g. Tesla energy generation & storage revenue and
cost), which SEC's companyfacts API omits, so segment margins are computable.

Value rules (inline XBRL spec):
  value = displayed number * 10**scale ; sign="-" makes it negative;
  format ixt:fixed-zero (a dash) means 0.

Usage: python src/xbrl_facts.py
"""

import glob
import json
import os
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_DIR = os.path.join(ROOT, "data", "filings")
OUT = os.path.join(ROOT, "data", "xbrl", "facts.jsonl")


def parse_value(tag):
    txt = tag.get_text(strip=True)
    fmt = (tag.get("format") or "").lower()
    if "zero" in fmt or txt in ("—", "–", "-", ""):
        v = 0.0
    else:
        digits = re.sub(r"[^\d.]", "", txt.replace(",", "") if "comma" not in fmt else txt.replace(".", "").replace(",", "."))
        if not digits:
            return None
        v = float(digits)
    v *= 10 ** int(tag.get("scale") or 0)
    if tag.get("sign") == "-":
        v = -v
    return v


def parse_contexts(soup):
    out = {}
    for c in soup.find_all("xbrli:context"):
        p = c.find("xbrli:period")
        s, e, i = p.find("xbrli:startdate"), p.find("xbrli:enddate"), p.find("xbrli:instant")
        dims = sorted((m.get("dimension"), m.get_text(strip=True))
                      for m in c.find_all(["xbrldi:explicitmember", "xbrldi:typedmember"]))
        out[c.get("id")] = {
            "start": s.get_text(strip=True) if s else None,
            "end": e.get_text(strip=True) if e else None,
            "instant": i.get_text(strip=True) if i else None,
            "dims": dims,
        }
    return out


def parse_units(soup):
    out = {}
    for u in soup.find_all("xbrli:unit"):
        meas = [m.get_text(strip=True).split(":")[-1] for m in u.find_all("xbrli:measure")]
        out[u.get("id")] = "/".join(meas)  # e.g. "USD", "USD/shares", "shares", "pure"
    return out


def facts_for(path):
    soup = BeautifulSoup(open(path, encoding="utf-8", errors="ignore").read(), "lxml")

    def dei(n):
        t = soup.find(attrs={"name": f"dei:{n}"})
        return t.get_text(strip=True) if t else None

    meta = {"ticker": dei("TradingSymbol"), "form": dei("DocumentType"),
            "fiscal_year": dei("DocumentFiscalYearFocus"), "fiscal_period": dei("DocumentFiscalPeriodFocus"),
            "source_file": os.path.basename(path)}
    ctx, units = parse_contexts(soup), parse_units(soup)
    seen, out = set(), []
    for tag in soup.find_all("ix:nonfraction"):
        v = parse_value(tag)
        c = ctx.get(tag.get("contextref"))
        if v is None or c is None:
            continue
        key = (tag.get("name"), tag.get("contextref"), tag.get("unitref"), v)
        if key in seen:  # the same fact is often displayed in several places
            continue
        seen.add(key)
        out.append({**meta, "concept": tag.get("name"), "value": v,
                    "unit": units.get(tag.get("unitref"), tag.get("unitref")),
                    "decimals": tag.get("decimals"), **c})
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    total = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for p in sorted(glob.glob(os.path.join(IN_DIR, "*.htm"))):
            facts = facts_for(p)
            for x in facts:
                f.write(json.dumps(x) + "\n")
            seg = sum(1 for x in facts if x["dims"])
            print(f"{facts[0]['ticker']:5} {facts[0]['form']:5} {facts[0]['fiscal_period']} FY{facts[0]['fiscal_year']}: "
                  f"{len(facts):5} unique facts ({seg} with segment/axis dimensions)")
            total += len(facts)
    print(f"TOTAL {total} facts -> {OUT}")


if __name__ == "__main__":
    main()
