"""Analysis panel and fixed-effects estimator used for the main results.

The panel combines the firm-year financial file with the adoption measures, lagged one
year (and led one year for the placebo test). Lags are built through the calendar year,
so a missing year for a firm never shifts another year's score into its place.
"""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

from . import config as cfg

ADOPT = ["hra_score", "hra_any", "hra_analytics", "hra_mention_density", "hra_ever_any"]
KEY = "hra_score_l1"                          # ordinal adoption score 0-3, lagged one year
DVS = ["roa", "ln_tobinq", "ln_rev_per_emp"]  # outcomes
# Controls in the fixed-effects models. Promoter holding is a single snapshot per firm, so
# PanelOLS drops it as absorbed by the firm effects (reported as "absorbed" in the paper).
# Firm age moves with calendar time and is absorbed by firm + year effects, so it is left out.
CTRL_FE = ["size", "lev", "promoter_pct"]
WINSORISE = ["roa", "ln_tobinq", "ln_rev_per_emp", "size", "lev", "turnover", "promoter_pct",
             "hra_mention_density_l1"]
LABELS = {"roa": "ROA", "ln_tobinq": "ln Tobin's Q", "ln_rev_per_emp": "ln Revenue per employee"}


def load_index():
    idx = pd.read_csv(cfg.HRA_INDEX_CSV).sort_values(["symbol", "fy_end"])
    if "hra_ever_any" not in idx:
        idx["hra_ever_any"] = idx.groupby("symbol").hra_any.cummax()
    return idx


def build_panel(verbose=True):
    """Return (df_use, idx): the estimation sample and the adoption index.

    df_use keeps firm-years with a lagged adoption score and the controls; each model then
    drops its own missing outcome (revenue per employee and turnover are observed less often).
    """
    idx = load_index()
    fin = pd.read_csv(cfg.FINANCIALS_CSV)
    df = fin.merge(idx[["symbol", "fy_end", "words", "low_text_flag"] + ADOPT], on=["symbol", "fy_end"], how="left")

    lag = idx[["symbol", "fy_end"] + ADOPT].copy()
    lag["fy_end"] += 1
    lag = lag.rename(columns={c: c + "_l1" for c in ADOPT})
    lead = idx[["symbol", "fy_end"] + ADOPT].copy()
    lead["fy_end"] -= 1
    lead = lead.rename(columns={c: c + "_f1" for c in ADOPT})
    df = df.merge(lag, on=["symbol", "fy_end"], how="left").merge(lead, on=["symbol", "fy_end"], how="left")

    n0 = len(df)
    df = df[~df.industry.str.contains("bank|financ|insurance|nbfc", case=False, na=False)].copy()
    n1 = len(df)

    # Revenue is in Rs crore, so ln_rev_per_emp is ln(crore per employee); the unit is a
    # constant and does not affect any fixed-effects coefficient.
    df["roa"] = df.pat / df.total_assets * 100
    df["tobinq"] = (df.market_cap + df.total_debt) / df.total_assets
    df["ln_tobinq"] = np.log(df.tobinq)
    df["ln_rev_per_emp"] = np.log(df.revenue / df.employees)
    df["size"] = np.log(df.total_assets)
    df["age_ln"] = np.log1p(df.fy_end - df.inc_year)
    df["lev"] = df.total_debt / df.total_assets
    df["turnover"] = df.turnover_pct

    # Winsorise at the 1st and 99th percentiles (over all non-financial firm-years).
    for c in WINSORISE:
        lo, hi = df[c].quantile([0.01, 0.99])
        df[c] = df[c].clip(lo, hi)

    df_use = df.dropna(subset=[KEY] + CTRL_FE).copy()
    if verbose:
        print(f"Firm-years: {n0} | after excluding financials: {n1} | with lagged score and controls: "
              f"{len(df_use)} | firms: {df_use.symbol.nunique()}")
    return df_use, idx


def fe(dep, regs, data):
    """Two-way (firm and year) fixed effects, standard errors clustered by firm."""
    d = data[[dep] + regs + ["symbol", "fy_end"]].dropna().set_index(["symbol", "fy_end"])
    mod = PanelOLS(d[dep], d[regs], entity_effects=True, time_effects=True, drop_absorbed=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def tidy(res, label):
    t = pd.DataFrame({"coef": res.params, "se": res.std_errors, "p": res.pvalues})
    t["model"] = label
    t["N"] = int(res.nobs)
    t["R2_within"] = res.rsquared_within
    return t.reset_index().rename(columns={"index": "variable"})
