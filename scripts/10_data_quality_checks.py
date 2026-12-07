"""Step 10. Data-quality checks on the financial data ('Robustness' section of the paper).

1. Flags implausible firm-years in financials.csv (asset turnover, margins, revenue per
   employee, year-on-year jumps, missing values) so they can be checked against the
   companies' own filings. The six one-off firm-years and the three firms with revenue
   problems listed in hra/config.py came out of that manual check.
2. Re-estimates the main fixed-effects model with and without those firm-years and with
   winsorised outcomes (13 estimates).

The models here are built directly from financials.csv (firm-demeaned OLS with year dummies,
singleton firms dropped, SE clustered by firm) and include firm age as a control, so they are
an independent rebuild of the main estimate rather than a copy of script 09.

Outputs in results/tables/:
  flagged_financials.csv
  table_data_quality_robustness.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402

CONTROLS = ["size", "age_ln", "lev", "promoter_pct"]
OUTCOMES = ["roa", "ln_tobinq", "ln_rev_per_emp"]
KEY = "hra_score_l1"


def year_of(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")


def flag_financials(fin):
    df = fin.sort_values(["symbol", "fy_end"]).reset_index(drop=True)
    df["asset_turnover"] = df.revenue / df.total_assets
    df["pat_margin"] = df.pat / df.revenue
    df["rev_per_emp_lakh"] = df.revenue / df.employees * 100          # crore -> lakh per employee
    df["rev_growth"] = df.groupby("symbol").revenue.pct_change()
    df["assets_growth"] = df.groupby("symbol").total_assets.pct_change()

    flags = pd.DataFrame(index=df.index)
    flags["low_asset_turnover"] = df.asset_turnover < 0.15
    flags["high_asset_turnover"] = df.asset_turnover > 4
    flags["extreme_margin"] = df.pat_margin.abs() > 0.40
    flags["rev_per_emp_odd"] = (df.rev_per_emp_lakh < 5) | (df.rev_per_emp_lakh > 5000)
    flags["revenue_jump"] = (df.rev_growth > 1.0) | (df.rev_growth < -0.5)
    flags["assets_jump"] = (df.assets_growth > 1.0) | (df.assets_growth < -0.5)
    flags["employees_missing"] = df.employees.isna()
    flags["revenue_or_assets_missing"] = df.revenue.isna() | df.total_assets.isna()

    df["flag_count"] = flags.sum(axis=1)
    df["flag_reasons"] = flags.apply(lambda r: ", ".join(r.index[r]), axis=1)
    bad = df[df.flag_count > 0].sort_values("flag_count", ascending=False)
    print(f"Rows: {len(df)} | flagged: {len(bad)} ({len(bad) / len(df):.0%})")
    print("Flags by type:")
    print(flags.sum().to_string())
    cols = ["symbol", "fy_end", "revenue", "pat", "total_assets", "employees",
            "asset_turnover", "pat_margin", "flag_reasons"]
    return bad[cols]


def build(fin, hra):
    fin = fin.copy()
    fin["year"] = year_of(fin.fy_end)
    h = hra.dropna(subset=["hra_score"])[["symbol", "fy_end", "hra_score"]].copy()
    h["year"] = year_of(h.fy_end) + 1                 # adoption score from the previous year
    h = h.rename(columns={"hra_score": KEY}).drop_duplicates(["symbol", "year"])
    df = fin.merge(h[["symbol", "year", KEY]], on=["symbol", "year"], how="inner")
    df["roa"] = df.pat / df.total_assets * 100
    df["ln_tobinq"] = np.log((df.market_cap + df.total_debt.fillna(0)) / df.total_assets)
    df["ln_rev_per_emp"] = np.log(df.revenue * 1e7 / df.employees)
    df["size"] = np.log(df.total_assets)
    df["age_ln"] = np.log((df.year - df.inc_year).clip(lower=1))
    df["lev"] = df.total_debt / df.total_assets
    return df.replace([np.inf, -np.inf], np.nan)


def fe(data, y, winsorise=False):
    cols = [y, KEY] + CONTROLS
    d = data[["symbol", "year"] + cols].dropna().copy()
    d = d[d.groupby("symbol").symbol.transform("size") > 1]
    if winsorise:
        lo, hi = d[y].quantile([0.01, 0.99])
        d[y] = d[y].clip(lo, hi)
    X = d[[KEY] + CONTROLS].join(pd.get_dummies(d.year, prefix="yr", drop_first=True, dtype=float))
    allv = pd.concat([d[y], X], axis=1)
    dm = allv - allv.groupby(d.symbol).transform("mean")        # firm fixed effects
    keep = [c for c in X.columns if dm[c].std() > 1e-9 or c == KEY]
    groups = d.symbol.astype("category").cat.codes
    m = sm.OLS(dm[y], dm[keep]).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return m.params[KEY], m.bse[KEY], m.pvalues[KEY], len(d), d.symbol.nunique()


def main():
    cfg.ensure_dirs()
    fin = pd.read_csv(cfg.FINANCIALS_CSV)
    hra = pd.read_csv(cfg.HRA_INDEX_CSV)

    print("1. FLAGGED FINANCIAL ROWS")
    flagged = flag_financials(fin)
    out = cfg.TABLES / "flagged_financials.csv"
    flagged.to_csv(out, index=False)
    print("Saved", cfg.rel(out))

    print("\n2. DATA-QUALITY ROBUSTNESS (effect of a one-level rise in last year's adoption score)")
    df = build(fin, hra)
    one_off = pd.Series([(s, y) in cfg.ONE_OFF_FIRM_YEARS for s, y in zip(df.symbol, df.year)],
                        index=df.index)
    n1 = len(cfg.ONE_OFF_FIRM_YEARS)
    specs = [
        ("A. Baseline (rebuilt, all rows)", df, False),
        (f"B. Drop {n1} one-off / non-operating rows", df[~one_off], False),
        ("C. Winsorise outcome at 1% / 99%", df, True),
        (f"D. Drop {n1} rows + winsorise", df[~one_off], True),
    ]
    rows = []
    for name, data, w in specs:
        for y in OUTCOMES:
            rows.append([name, y, *fe(data, y, w)])
    bad_rev = ", ".join(sorted(cfg.REVENUE_PROBLEM_FIRMS))
    d2 = df[~one_off & ~df.symbol.isin(cfg.REVENUE_PROBLEM_FIRMS)]
    rows.append([f"E. Rev/employee: drop {bad_rev} + the {n1} rows + winsorise",
                 "ln_rev_per_emp", *fe(d2, "ln_rev_per_emp", True)])

    res = pd.DataFrame(rows, columns=["spec", "outcome", "coef", "se", "p", "N", "firms"])
    with pd.option_context("display.width", 220, "display.max_colwidth", 70,
                           "display.float_format", "{:,.4f}".format):
        print(res.to_string(index=False))
    print(f"\nEstimates with p < 0.10: {(res.p < 0.10).sum()} of {len(res)} "
          f"(p ranges from {res.p.min():.2f} to {res.p.max():.2f})")
    out = cfg.TABLES / "table_data_quality_robustness.csv"
    res.to_csv(out, index=False)
    print("Saved", cfg.rel(out))


if __name__ == "__main__":
    main()
