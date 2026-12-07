"""Step 4. Parse employee headcount and turnover from the BRSR text windows saved in step 1.

Writes data/financials/brsr_extracted.csv and a 15-row sample (brsr_manual_check.csv) to
check by hand against the annual reports.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import brsr                 # noqa: E402
from hra import config as cfg          # noqa: E402


def main():
    cfg.ensure_dirs()
    ex = brsr.extract(pd.read_csv(cfg.BRSR_CANDIDATES_CSV))
    ex.to_csv(cfg.BRSR_EXTRACTED_CSV, index=False)
    print("Headcounts set to missing because they are far from the company's other years:", ex.attrs["n_suspect"])
    print("Company-years with BRSR candidates:", len(ex), "| companies:", ex.symbol.nunique())

    print("\nShare extracted, by fiscal-year end:")
    t = ex.groupby("fy_end").agg(reports=("symbol", "size"),
                                 employees=("employees_total", lambda s: s.notna().mean()),
                                 workers_found=("workers_found", "mean"),
                                 turnover=("turnover_total", lambda s: s.notna().mean()),
                                 turnover_high_conf=("turnover_conf", lambda s: (s == "high").mean()))
    print(t.round(2).to_string())

    # consistency: this year's turnover should equal the "previous year" column of next year's report
    nxt = ex[["symbol", "fy_end", "turnover_prev_total"]].copy()
    nxt["fy_end"] -= 1
    m = ex.merge(nxt, on=["symbol", "fy_end"], suffixes=("", "_next")).dropna(subset=["turnover_total", "turnover_prev_total_next"])
    if len(m):
        agree = ((m.turnover_total - m.turnover_prev_total_next).abs() <= 0.6).mean()
        print(f"\nTurnover in year t equals the previous-year figure in the next report in {agree:.0%} of {len(m)} pairs")
    a = ex.sort_values(["symbol", "fy_end"]).copy()
    a["prev"] = a.groupby("symbol").workforce.shift(1)
    ratio = (a.workforce / a.prev).dropna()
    print(f"Workforce: year-to-year change between -50% and +100% in {((ratio > 0.5) & (ratio < 2)).mean():.0%} of {len(ratio)} pairs")

    chk = ex.sample(min(15, len(ex)), random_state=5)[["symbol", "fy", "page_employees", "employees_total", "workers_total",
                                                        "page_turnover", "turnover_male", "turnover_female",
                                                        "turnover_total", "turnover_conf"]]
    chk.to_csv(cfg.BRSR_CHECK_CSV, index=False)
    print("\nSaved", cfg.rel(cfg.BRSR_EXTRACTED_CSV), "and", cfg.rel(cfg.BRSR_CHECK_CSV))


if __name__ == "__main__":
    main()
