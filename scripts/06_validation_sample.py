"""Step 6. Draw the validation sample and prepare the files for manual coding.

Sample: 35 reports with a code score of 1 or more (15 at level 1, 15 at level 2, 5 at level 3)
and 15 reports with a score of 0 and at least 20,000 words. All matched sentences in the
35 scored reports are exported for a genuine / not-genuine judgement.

With --hints, the score-0 reports are downloaded to data/validation/pdfs/ and a wider
keyword search lists the pages worth reading (zero_score_hints.csv), so that adopters the
dictionary missed can be found.

Running this script again overwrites validation_reports.csv and validation_mentions.csv
(not the labelled files).
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402

SEED = 42
PER_LEVEL = [(1, 15), (2, 15), (3, 5)]
N_ZERO = 15

# Wider than the scoring dictionary on purpose, to find anything the code missed.
HR = r"(?:\bhr\b|human\s+resources?|people|employees?|workforce|talent|recruit\w*)"
BROAD = [
    ("analytics near HR", rf"analytics.{{0,80}}{HR}|{HR}.{{0,80}}analytics"),
    ("HR system or platform", r"\b(?:hrms|hris|hcm|e-?hr)\b|hr\s+(?:system|platform|software|portal|tool|app)|human\s+resources?\s+(?:system|platform|software|portal)"),
    ("digital HR", r"digital\w*.{0,40}\b(?:hr|human\s+resources?)\b|\b(?:hr|human\s+resources?)\b.{0,40}digital"),
    ("AI in HR", rf"\b(?:ai|artificial\s+intelligence|machine\s+learning|chatbot)\b.{{0,80}}{HR}|{HR}.{{0,80}}\b(?:ai|artificial\s+intelligence|machine\s+learning|chatbot)\b"),
    ("employee self-service app", r"self[\s-]?service.{0,60}employee|employee.{0,60}self[\s-]?service"),
    ("named HR vendors", r"successfactors|darwinbox|workday|zinghr|keka|greythr|oracle\s+hcm|peoplesoft"),
]
BROAD = [(n, re.compile(p, re.I | re.S)) for n, p in BROAD]


def draw_sample():
    rep = pd.read_csv(cfg.HRA_INDEX_CSV)
    men = pd.read_csv(cfg.MENTIONS_CSV)
    pos = rep[rep.hra_score >= 1]
    neg = rep[(rep.hra_score == 0) & (rep.words > 20000)]
    parts = []
    for lvl, n in PER_LEVEL:
        g = pos[pos.hra_score == lvl]
        parts.append(g.sample(min(n, len(g)), random_state=SEED))
    pos_s = pd.concat(parts)
    neg_s = neg.sample(min(N_ZERO, len(neg)), random_state=SEED)
    sample = pd.concat([pos_s, neg_s]).reset_index(drop=True)

    reports = sample[["symbol", "fy", "hra_score", "n_mentions"]].copy()
    reports["manual_score"] = ""
    reports["coder2_score"] = ""
    reports.to_csv(cfg.VAL_REPORTS_CSV, index=False)

    keys = set(zip(pos_s.symbol, pos_s.fy))
    m = men[[(s, f) in keys for s, f in zip(men.symbol, men.fy)]].copy()
    m["genuine"] = ""
    m.to_csv(cfg.VAL_MENTIONS_CSV, index=False)
    print(f"Sample: {len(reports)} reports ({int((reports.hra_score >= 1).sum())} with a score, "
          f"{int((reports.hra_score == 0).sum())} with score 0); {len(m)} matched sentences to judge")


def hints_for_pdf(path, max_hits=10):
    from hra.scoring import read_pages
    hits = []
    for pno, page in enumerate(read_pages(path)):
        text = re.sub(r"\s+", " ", page)
        for name, rx in BROAD:
            m = rx.search(text)                       # one hit per kind per page is enough
            if m:
                s, e = max(0, m.start() - 120), min(len(text), m.end() + 120)
                hits.append(dict(page=pno + 1, kind=name, text=text[s:e]))
    return hits[:max_hits]


def zero_score_hints():
    from hra import nse
    cfg.VAL_PDF_DIR.mkdir(parents=True, exist_ok=True)
    reports = pd.read_csv(cfg.VAL_REPORTS_CSV)
    zero = reports[reports.hra_score == 0]
    session, rows = nse.new_session(), []
    for _, r in zero.iterrows():
        dest = cfg.VAL_PDF_DIR / f"{r.symbol}_{r.fy}.pdf"
        ok = dest.exists()
        if not ok:
            try:
                url = nse.get_report_links(session, r.symbol, cfg.FY_WANTED).get(r.fy)
                for u in (nse.candidate_urls(url) if url else []):
                    if nse.fetch_pdf(session, u, dest)[0]:
                        ok = True
                        break
            except Exception as ex:
                print(r.symbol, r.fy, "download error:", str(ex)[:80])
            nse.pause()
        if not ok:
            print(r.symbol, r.fy, "-> could not download; open it from the NSE website")
            continue
        h = hints_for_pdf(dest)
        rows += [dict(symbol=r.symbol, fy=r.fy, **x) for x in h]
        print(r.symbol, r.fy, "->", len(h), "places worth reading")
    pd.DataFrame(rows, columns=["symbol", "fy", "page", "kind", "text"]).to_csv(cfg.ZERO_HINTS_CSV, index=False)
    print("Saved", cfg.rel(cfg.ZERO_HINTS_CSV))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hints", action="store_true", help="download the score-0 reports and search them more widely")
    ap.add_argument("--hints-only", action="store_true", help="skip drawing the sample (keep the existing one)")
    a = ap.parse_args()
    cfg.ensure_dirs()
    if not a.hints_only:
        draw_sample()
    if a.hints or a.hints_only:
        zero_score_hints()


if __name__ == "__main__":
    main()
