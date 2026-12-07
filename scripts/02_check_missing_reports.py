"""Step 2. List the annual reports that NSE lists but that could not be scored.

Writes data/collection/missing_reports.csv and compares the length of the reports we have
for companies with and without missing years (a rough check for selective missingness).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402


def main():
    cs = pd.read_csv(cfg.COMPANY_STATUS_CSV).drop_duplicates("symbol", keep="last")
    rep = pd.read_csv(cfg.REPORTS_SCORED_CSV).drop_duplicates(["symbol", "fy"])
    have = set(zip(rep.symbol, rep.fy))

    rows = []
    for _, r in cs[cs.status.isin(["done", "partial"])].iterrows():
        for fy in str(r.years_found).split(","):
            if fy and fy != "nan":
                rows.append(dict(symbol=r.symbol, fy=fy, have=(r.symbol, fy) in have))
    exp = pd.DataFrame(rows)
    miss = exp[~exp.have]
    miss.to_csv(cfg.MISSING_REPORTS_CSV, index=False)
    print(f"Reports expected: {len(exp)} | scored: {int(exp.have.sum())} | missing: {len(miss)} ({len(miss) / len(exp):.1%})")

    size = rep.groupby("symbol").agg(avg_pages=("pages", "mean"), avg_words=("words", "mean"))
    co = exp.groupby("symbol").agg(n_expected=("have", "size"),
                                   n_missing=("have", lambda s: int((~s).sum()))).join(size, how="left")
    co["any_missing"] = co.n_missing > 0
    print("\nCompanies with at least one missing year:", int(co.any_missing.sum()), "of", len(co))
    print("\nMedian length of the reports we do have, companies with vs without missing years:")
    print(co.groupby("any_missing")[["avg_pages", "avg_words"]].median().round(0).to_string())
    none = co[co.avg_pages.isna()]
    print(f"\nCompanies with no readable report at all ({len(none)}):", ", ".join(none.index))
    print("\nSaved", cfg.rel(cfg.MISSING_REPORTS_CSV))


if __name__ == "__main__":
    main()
