"""Step 12. Sample flow from the company universe to the final panel (Table S4) and a check of
whether firms with missing annual reports differ from firms with all four years ('Limitations').

Outputs in results/tables/:
  tableS4_sample_flow.txt
  missing_reports_selection.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402
from hra.utils import Tee        # noqa: E402


def yr(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")


def sample_flow(status, comp, log, scored, hra, fin, miss):
    say = Tee()
    say("STEP 1 - COMPANY UNIVERSE")
    say(f"  Rows in company_status: {len(status)} | distinct companies: {status.symbol.nunique()}")
    say("  Status counts:")
    say(status.status.value_counts().to_string())
    say(f"  Non-financial companies in companies_full: {comp.symbol.nunique()}")

    say("\nSTEP 2 - ANNUAL REPORT COLLECTION (report_log)")
    say(f"  Download attempts: {len(log)} | companies: {log.symbol.nunique()}")
    say(pd.crosstab(log.fy, log.status, margins=True).to_string())
    say("  Most common failure reasons:")
    say(log[log.status != "ok"].detail.astype(str).str[:60].value_counts().head(6).to_string())

    say("\nSTEP 3 - REPORTS SCORED")
    say(f"  Scored reports: {len(scored)} | companies with at least one scored report: "
        f"{scored.symbol.nunique()}")
    say("  Scored reports by fiscal year:")
    say(scored.groupby("fy").size().to_string())
    say("  Companies by number of scored years:")
    say(scored.groupby("symbol").size().value_counts().sort_index().to_string())
    say(f"  Companies with no scored report: {comp.symbol.nunique() - scored.symbol.nunique()}")
    say(f"  Company-years still missing (missing_reports.csv): {len(miss)}")

    say("\nSTEP 4 - FINANCIAL AND WORKFORCE DATA (financials.csv)")
    say(f"  Rows: {len(fin)} | firms: {fin.symbol.nunique()}")
    say("  Non-missing values by variable:")
    for c in ["total_assets", "total_debt", "market_cap", "pat", "revenue", "employees",
              "turnover_pct", "inc_year", "promoter_pct"]:
        if c in fin.columns:
            say(f"    {c:14s} {int(fin[c].notna().sum()):5d} of {len(fin)}  ({fin[c].notna().mean():.0%})")

    say("\nSTEP 5 - MERGE WITH ONE-YEAR-LAGGED ADOPTION")
    fin = fin.copy()
    fin["year"] = yr(fin.fy_end)
    h = hra.dropna(subset=["hra_score"])[["symbol", "fy_end", "hra_score"]].copy()
    h["year"] = yr(h.fy_end) + 1
    h = h.rename(columns={"hra_score": "hra_l1"}).drop_duplicates(["symbol", "year"])[["symbol", "year", "hra_l1"]]
    m = fin.merge(h, on=["symbol", "year"], how="left")
    m2 = m[m.hra_l1.notna()].copy()
    say(f"  Financial firm-years: {len(m)}")
    say(f"  With a lagged adoption score: {len(m2)} firm-years, {m2.symbol.nunique()} firms")
    say("  Firm-years by fiscal year (with lagged score):")
    say(m2.groupby("year").size().to_string())
    checks = {
        "ROA (pat and total_assets)": m2.pat.notna() & m2.total_assets.notna(),
        "Tobin's Q (market_cap, total_assets)": m2.market_cap.notna() & m2.total_assets.notna(),
        "Revenue per employee (revenue and employees)": m2.revenue.notna() & m2.employees.notna(),
        "Turnover (turnover_pct)": m2.turnover_pct.notna(),
    }
    say("  Firm-years with the inputs for each outcome (before control variables):")
    for k, v in checks.items():
        say(f"    {k:46s} {int(v.sum()):5d}  ({m2[v].symbol.nunique()} firms)")
    all_ctrl = (m2.total_assets.notna() & m2.total_debt.notna() & m2.inc_year.notna()
                & m2.promoter_pct.notna())
    say(f"  Firm-years with all four controls (size, age, leverage, promoter): {int(all_ctrl.sum())}")
    return say


def missing_report_selection(scored, hra, fin):
    say = Tee()
    n_all = len(cfg.FY_WANTED)
    n_years = scored.groupby("symbol").size().rename("years_scored").reset_index()
    n_years["group"] = np.where(n_years.years_scored == n_all, "All four years", "One or two years missing")
    size = fin.groupby("symbol").total_assets.median().rename("median_assets").reset_index()
    d = n_years.merge(size, on="symbol", how="left")

    say("Firms by group:")
    say(d.group.value_counts().to_string())
    say("\nMedian total assets (Rs crore) by group:")
    say(d.groupby("group").median_assets.agg(["count", "median"]).round(0).to_string())
    a = d[d.group == "All four years"].median_assets.dropna()
    b = d[d.group != "All four years"].median_assets.dropna()
    above = (b > d.median_assets.median()).sum()
    say(f"\nFirms with gaps above the overall median size: {above} of {len(b)} ({above / len(b):.0%})")
    say(f"Mann-Whitney test, gap firms vs complete firms: p = {mannwhitneyu(b, a, alternative='two-sided').pvalue:.3f}")

    h = hra.dropna(subset=["hra_score"]).copy()
    h["any"] = (h.hra_score >= 1).astype(int)
    d2 = d.merge(h.groupby("symbol")["any"].mean().rename("share_years_adopting").reset_index(),
                 on="symbol", how="left")
    say("\nAverage share of scored years with any adoption (score 1 or more):")
    say(d2.groupby("group").share_years_adopting.agg(["count", "mean"]).round(2).to_string())

    say("\nWhich fiscal years are missing for the gap firms:")
    have = scored.groupby("symbol").fy.apply(set)
    counts = {}
    for s in d[d.group != "All four years"].symbol:
        for fy in set(cfg.FY_WANTED) - have.get(s, set()):
            counts[fy] = counts.get(fy, 0) + 1
    say(pd.Series(counts).sort_index().to_string())
    return say


def main():
    cfg.ensure_dirs()
    status = pd.read_csv(cfg.COMPANY_STATUS_CSV)
    comp = pd.read_csv(cfg.COMPANIES_CSV)
    log = pd.read_csv(cfg.REPORT_LOG_CSV)
    scored = pd.read_csv(cfg.REPORTS_SCORED_CSV)
    hra = pd.read_csv(cfg.HRA_INDEX_CSV)
    fin = pd.read_csv(cfg.FINANCIALS_CSV)
    miss = pd.read_csv(cfg.MISSING_REPORTS_CSV)

    print("=== TABLE S4: SAMPLE FLOW ===")
    sample_flow(status, comp, log, scored, hra, fin, miss).save(cfg.TABLES / "tableS4_sample_flow.txt")
    print("\n=== FIRMS WITH MISSING REPORTS ===")
    missing_report_selection(scored, hra, fin).save(cfg.TABLES / "missing_reports_selection.txt")
    print("\nSaved", cfg.rel(cfg.TABLES / "tableS4_sample_flow.txt"), "and",
          cfg.rel(cfg.TABLES / "missing_reports_selection.txt"))


if __name__ == "__main__":
    main()
