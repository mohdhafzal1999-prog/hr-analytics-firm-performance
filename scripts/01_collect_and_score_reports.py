"""Step 1. Download, score and delete the annual reports of all non-financial NIFTY 500 firms.

For every company, one report at a time, this script
  1. asks NSE for the annual-report links (FY2021-22 to FY2024-25),
  2. downloads the PDF to a temporary folder (trying NSE's older host if the file is cut off),
  3. scores it for HR analytics adoption (0-3) and saves the matched sentences and the BRSR
     turnover / headcount text windows,
  4. deletes the PDF.
Only small CSV files are kept, and the run is resumable: run it again and it continues
where it stopped. Finally it builds data/collection/hra_index_full.csv (adoption measures).

Usage
  python scripts/01_collect_and_score_reports.py --self-test           # check the dictionary
  python scripts/01_collect_and_score_reports.py --max-companies 3     # small test run
  python scripts/01_collect_and_score_reports.py --max-companies 100   # about 1 hour per run
  python scripts/01_collect_and_score_reports.py --index-only          # rebuild the index only
"""
import argparse
import gc
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg            # noqa: E402
from hra import nse                    # noqa: E402
from hra.measures import build_adoption_index   # noqa: E402
from hra.scoring import score_pdf, self_test     # noqa: E402
from hra.utils import append_csv       # noqa: E402

FAILS_BEFORE_BACKOFF = 5    # consecutive link-lookup failures before pausing
MAX_BACKOFFS = 3            # pauses of 3 minutes before giving up for this run
MAX_PARTIAL_VISITS = 3      # companies with failed downloads are retried at most this often


def companies(nifty500_csv=None):
    if cfg.COMPANIES_CSV.exists():
        return pd.read_csv(cfg.COMPANIES_CSV)
    comp = nse.nonfinancial_nifty500(nifty500_csv, random_state=cfg.RANDOM_STATE)
    comp.to_csv(cfg.COMPANIES_CSV, index=False)
    return comp


def run(max_companies, tmp_dir, nifty500_csv=None):
    comp = companies(nifty500_csv)
    print(len(comp), "non-financial companies in the list")

    log = pd.read_csv(cfg.REPORT_LOG_CSV) if cfg.REPORT_LOG_CSV.exists() else pd.DataFrame(columns=["symbol", "fy", "status", "detail"])
    ok_reports = set(zip(log[log.status == "ok"].symbol, log[log.status == "ok"].fy))
    cs = pd.read_csv(cfg.COMPANY_STATUS_CSV) if cfg.COMPANY_STATUS_CSV.exists() else pd.DataFrame(columns=["symbol", "status", "years_found"])
    partial_counts = cs[cs.status == "partial"].symbol.value_counts()
    finished = set(cs[cs.status.isin(["done", "too_few_years", "no_links"])].symbol)
    finished |= set(partial_counts[partial_counts >= MAX_PARTIAL_VISITS].index)
    todo = [s for s in comp.symbol if s not in finished]
    print(len(todo), "companies still to do;", len(finished), "finished")

    session = nse.new_session()
    processed, consecutive_fail, backoffs = 0, 0, 0
    for sym in todo:
        if processed >= max_companies:
            break
        try:
            links = nse.get_report_links(session, sym, cfg.FY_WANTED)
            consecutive_fail = 0
        except Exception as ex:
            consecutive_fail += 1
            print(sym, "link lookup failed:", str(ex)[:80])
            if consecutive_fail >= FAILS_BEFORE_BACKOFF:
                backoffs += 1
                if backoffs > MAX_BACKOFFS:
                    print("Too many failures in a row - stopping. Run again later.")
                    break
                print("Pausing 3 minutes (the exchange may be limiting requests)...")
                time.sleep(180)
                session, consecutive_fail = nse.new_session(), 0
            nse.pause()
            continue

        years = [fy for fy in cfg.FY_WANTED if fy in links]
        status = "no_links" if not links else ("too_few_years" if len(years) < cfg.MIN_YEARS else "done")
        if status == "done":
            for fy in years:
                if (sym, fy) in ok_reports:
                    continue
                dest = os.path.join(tmp_dir, f"{sym}_{fy}.pdf")
                got, detail, tried = False, "", 0
                for url in nse.candidate_urls(links[fy]):
                    tried += 1
                    ok, detail = nse.fetch_pdf(session, url, dest)
                    if ok:
                        try:
                            row, snips, brsr = score_pdf(dest, sym, fy)
                            append_csv([row], cfg.REPORTS_SCORED_CSV)
                            append_csv(snips, cfg.MENTIONS_CSV)
                            append_csv(brsr, cfg.BRSR_CANDIDATES_CSV)
                            append_csv([dict(symbol=sym, fy=fy, status="ok",
                                             detail=detail + (" (older host)" if tried > 1 else ""))], cfg.REPORT_LOG_CSV)
                            got = True
                        except Exception as ex:
                            detail = "unreadable: " + str(ex)[:100]
                    if os.path.exists(dest):
                        os.remove(dest)
                    if got:
                        break
                    nse.pause()
                if not got:
                    append_csv([dict(symbol=sym, fy=fy, status="failed", detail=f"{detail} ({tried} link(s) tried)")], cfg.REPORT_LOG_CSV)
                    status = "partial"
                nse.pause()

        append_csv([dict(symbol=sym, status=status, years_found=",".join(years))], cfg.COMPANY_STATUS_CSV)
        processed += 1
        print(f"{sym}: {status} ({len(years)} of {len(cfg.FY_WANTED)} years found)")
        gc.collect()
    print("\nThis run processed", processed, "companies. Run again to continue.")


def progress_and_index():
    if cfg.COMPANY_STATUS_CSV.exists():
        cs = pd.read_csv(cfg.COMPANY_STATUS_CSV)
        print("Company status:\n", cs.drop_duplicates("symbol", keep="last").status.value_counts().to_string())
    if cfg.REPORT_LOG_CSV.exists():
        lg = pd.read_csv(cfg.REPORT_LOG_CSV)
        print("\nReport status:\n", lg.status.value_counts().to_string())
        print("\nMost common failure reasons:\n", lg[lg.status == "failed"].detail.str[:40].value_counts().head(5).to_string())

    rep = build_adoption_index(pd.read_csv(cfg.REPORTS_SCORED_CSV))
    rep.to_csv(cfg.HRA_INDEX_CSV, index=False)
    print(f"\n{len(rep)} reports from {rep.symbol.nunique()} companies -> {cfg.rel(cfg.HRA_INDEX_CSV)}")
    print("\nScore distribution by fiscal-year end (counts):")
    print(rep.groupby("fy_end").hra_score.value_counts().unstack(fill_value=0))
    print("\nShare with score >= 1:", round(rep.hra_any.mean(), 3), "| score >= 2:", round(rep.hra_analytics.mean(), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-companies", type=int, default=100, help="companies to visit in this run")
    ap.add_argument("--tmp-dir", default=None, help="where PDFs are kept while being scored")
    ap.add_argument("--nifty500-csv", default=None, help="local copy of ind_nifty500list.csv if the download fails")
    ap.add_argument("--self-test", action="store_true", help="only check the scoring dictionary")
    ap.add_argument("--index-only", action="store_true", help="only rebuild hra_index_full.csv from reports_scored.csv")
    a = ap.parse_args()

    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not self_test(verbose=False):
        sys.exit("Scoring self-test failed; run with --self-test to see which sentence.")
    cfg.ensure_dirs()
    if not a.index_only:
        with tempfile.TemporaryDirectory(dir=a.tmp_dir) as tmp:
            run(a.max_companies, tmp, a.nifty500_csv)
    progress_and_index()


if __name__ == "__main__":
    main()
