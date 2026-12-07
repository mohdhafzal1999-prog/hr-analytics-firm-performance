"""Step 3. Download financial statements and market data from Yahoo Finance.

For each scored company (ticker SYMBOL.NS) and each outcome year FY2022-23 to FY2024-25:
total assets, total debt, profit after tax, revenue (Rs crore), market capitalisation at
31 March (closing price x shares outstanding), the first year of price history (a rough
age proxy) and today's insider holding (a rough promoter-holding proxy, one snapshot per firm).

Resumable: companies already in the log are skipped. Yahoo Finance data are for research
use; check its terms before redistributing the downloaded file.
"""
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402

CRORE = 1e7   # Yahoo reports rupees; convert to Rs crore


def pick(df, names):
    if df is None or len(df) == 0:
        return None
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def value_for_year(series, fy_end):
    """Value of the statement column whose period ends inside the fiscal year ending March fy_end."""
    if series is None:
        return np.nan
    lo, hi = pd.Timestamp(fy_end - 1, 4, 1), pd.Timestamp(fy_end, 3, 31)
    best = None
    for col, v in series.items():
        d = pd.Timestamp(col)
        if d.tzinfo is not None:
            d = d.tz_localize(None)
        if lo <= d <= hi and pd.notna(v) and (best is None or d > best[0]):
            best = (d, v)
    return np.nan if best is None else float(best[1])


def price_at(hist, fy_end):
    """Last closing price on or before 31 March of fy_end."""
    if hist is None or len(hist) == 0:
        return np.nan
    h = hist["Close"].dropna().copy()
    h.index = pd.to_datetime(h.index).tz_localize(None)
    h = h[h.index <= pd.Timestamp(fy_end, 3, 31)]
    return float(h.iloc[-1]) if len(h) else np.nan


def fetch_company(sym):
    import yfinance as yf
    t = yf.Ticker(sym + ".NS")
    inc, bs = t.financials, t.balance_sheet
    hist = t.history(period="max", auto_adjust=False)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    revenue = pick(inc, ["Total Revenue", "Operating Revenue"])
    profit = pick(inc, ["Net Income Common Stockholders", "Net Income"])
    assets = pick(bs, ["Total Assets"])
    debt = pick(bs, ["Total Debt"])
    shares = pick(bs, ["Ordinary Shares Number", "Share Issued"])
    listing_year = int(pd.to_datetime(hist.index).min().year) if hist is not None and len(hist) else np.nan
    insiders = info.get("heldPercentInsiders")
    rows = []
    for fy_end in cfg.OUTCOME_FY_ENDS:
        sh, px = value_for_year(shares, fy_end), price_at(hist, fy_end)
        rows.append(dict(
            symbol=sym, fy_end=fy_end,
            total_assets=value_for_year(assets, fy_end) / CRORE,
            total_debt=value_for_year(debt, fy_end) / CRORE,
            pat=value_for_year(profit, fy_end) / CRORE,
            revenue=value_for_year(revenue, fy_end) / CRORE,
            market_cap=(px * sh / CRORE) if pd.notna(px) and pd.notna(sh) else np.nan,
            listing_year=listing_year,
            insiders_pct_snapshot=(insiders * 100) if insiders is not None else np.nan))
    return rows


def main():
    cfg.ensure_dirs()
    symbols = sorted(pd.read_csv(cfg.REPORTS_SCORED_CSV).symbol.unique())
    done = set(pd.read_csv(cfg.YF_LOG_CSV).symbol) if cfg.YF_LOG_CSV.exists() else set()
    todo = [s for s in symbols if s not in done]
    print(len(symbols), "companies;", len(done), "already done;", len(todo), "to do now")

    for sym in todo:
        rows, err = [], ""
        for _ in range(2):
            try:
                rows, err = fetch_company(sym), ""
                break
            except Exception as ex:
                err = str(ex)[:100]
                time.sleep(5)
        if rows:
            pd.DataFrame(rows).to_csv(cfg.YF_CSV, mode="a", header=not cfg.YF_CSV.exists(), index=False)
        n_found = int(sum(pd.notna(r["total_assets"]) for r in rows))
        pd.DataFrame([dict(symbol=sym, years_with_assets=n_found, error=err)]).to_csv(
            cfg.YF_LOG_CSV, mode="a", header=not cfg.YF_LOG_CSV.exists(), index=False)
        print(sym, "| years with data:", n_found, "|", err)
        time.sleep(random.uniform(1.0, 2.0))

    fin = pd.read_csv(cfg.YF_CSV)
    print("\nCompanies with data:", fin.symbol.nunique(), "of", len(symbols))
    cols = ["total_assets", "total_debt", "pat", "revenue", "market_cap", "listing_year", "insiders_pct_snapshot"]
    print("Share of company-years filled (%):")
    print((fin[cols].notna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
