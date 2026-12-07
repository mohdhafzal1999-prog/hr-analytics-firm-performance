"""Step 5. Build the analysis-ready firm-year file data/financials/financials.csv.

Merges the Yahoo Finance data (step 3) with industry (NSE list) and the BRSR workforce and
turnover figures (step 4), then
  * sets revenue <= 0 to missing (it cannot be logged),
  * blanks companies whose Tobin's Q exceeds 30 in every year, which points to wrongly
    scaled Yahoo figures (in the paper this removes one firm; listed in needs_manual_fill.csv),
  * keeps turnover only where the parsed BRSR row passed the male/female/total check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402

TOBINQ_SCALE_LIMIT = 30


def main():
    fin = pd.read_csv(cfg.YF_CSV)
    ex = pd.read_csv(cfg.BRSR_EXTRACTED_CSV)
    comp = pd.read_csv(cfg.COMPANIES_CSV)

    df = fin.merge(comp[["symbol", "industry"]], on="symbol", how="left")
    df = df.merge(ex[["symbol", "fy_end", "workforce", "turnover_total", "turnover_conf"]], on=["symbol", "fy_end"], how="left")
    df.loc[df.revenue <= 0, "revenue"] = np.nan

    q = (df.market_cap + df.total_debt) / df.total_assets
    allbad = df.assign(q=q).groupby("symbol").q.apply(lambda s: s.notna().any() and bool((s.dropna() > TOBINQ_SCALE_LIMIT).all()))
    suspect = list(allbad[allbad].index)
    for c in ["total_assets", "total_debt", "pat", "revenue", "market_cap"]:
        df.loc[df.symbol.isin(suspect), c] = np.nan
    pd.DataFrame({"symbol": suspect}).to_csv(cfg.NEEDS_MANUAL_FILL_CSV, index=False)
    print("Companies blanked because their figures look wrongly scaled:", suspect)

    df["turnover_pct"] = np.where(df.turnover_conf == "high", df.turnover_total, np.nan)

    out = pd.DataFrame({
        "symbol": df.symbol, "fy_end": df.fy_end, "industry": df.industry,
        "ownership_type": "",                         # not available from free sources
        "promoter_pct": df.insiders_pct_snapshot,     # insider holding, one snapshot per firm (rough proxy)
        "inc_year": df.listing_year,                  # first year of price history (rough age proxy)
        "total_assets": df.total_assets, "total_debt": df.total_debt, "market_cap": df.market_cap,
        "pat": df.pat, "revenue": df.revenue,
        "employees": df.workforce, "turnover_pct": df.turnover_pct})
    out.to_csv(cfg.FINANCIALS_CSV, index=False)

    print(f"\nSaved {cfg.rel(cfg.FINANCIALS_CSV)}: {len(out)} rows, {out.symbol.nunique()} companies")
    cols = ["total_assets", "total_debt", "market_cap", "pat", "revenue", "employees", "turnover_pct", "promoter_pct"]
    print("\nShare of rows filled (%):")
    print((out[cols].notna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
