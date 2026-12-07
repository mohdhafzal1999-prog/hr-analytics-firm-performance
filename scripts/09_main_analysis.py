"""Step 9. Main analysis: Tables 3-6 of the paper and the related checks in the text.

Outputs in results/tables/ (numbered as in the manuscript):
  table3_descriptives.csv          Table 3   descriptive statistics (estimation sample)
  tableS1_correlations.csv (+ _pvalues)    Table S1  pairwise correlations
  table4_fixed_effects.csv         Table 4   firm and year fixed effects, SE clustered by firm
  table4_pooled_ols.csv                      pooled OLS with industry and year dummies (text)
  table4_effect_bounds.csv                   95% CI, equivalence (TOST) bounds, minimum detectable effects
  table4_industry_year_fe.csv                firm + industry-by-year effects (text)
  table5_mediation.csv             Table 5   mediation through employee turnover, firm bootstrap
  table6_robustness.csv            Table 6   alternative measures, placebo, sub-samples
  tableS5_industries.csv           Table S5  industry classification and cell sizes
  vif.csv                                    variance inflation factors

Usage: python scripts/09_main_analysis.py [--bootstrap 300]
The paper uses 300 bootstrap draws (seed 42); more draws give a smoother interval.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg                                    # noqa: E402
from hra.panel import CTRL_FE, DVS, KEY, build_panel, fe, tidy  # noqa: E402
from hra.utils import pd_display                               # noqa: E402

DESC_VARS = [KEY, "roa", "ln_tobinq", "ln_rev_per_emp", "turnover", "size", "age_ln", "lev", "promoter_pct"]
Z_TOST = stats.norm.ppf(0.95)    # two one-sided tests at 5% = 90% CI inside the bounds
MDE_FACTOR = 2.8                 # 1.96 + 0.84: two-tailed 5% test with 80% power


def descriptives(df):
    desc = df[DESC_VARS].describe(percentiles=[.25, .5, .75]).T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc.round(3).to_csv(cfg.TABLES / "table3_descriptives.csv")
    print("\nTABLE 3 - descriptive statistics\n", desc.round(3).to_string())

    corr = df[DESC_VARS].corr()

    def p(a, b):
        x = df[[a, b]].dropna()
        return stats.pearsonr(x[a], x[b])[1] if len(x) > 2 else np.nan
    pvals = pd.DataFrame({a: {b: p(a, b) for b in DESC_VARS} for a in DESC_VARS})
    corr.round(3).to_csv(cfg.TABLES / "tableS1_correlations.csv")
    pvals.round(4).to_csv(cfg.TABLES / "tableS1_correlations_pvalues.csv")

    X = sm.add_constant(df[[KEY, "size", "age_ln", "lev", "promoter_pct"]].dropna())
    vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=X.columns[1:])
    vif.round(2).rename("VIF").to_csv(cfg.TABLES / "vif.csv")


def main_models(df):
    main = {dv: fe(dv, [KEY] + CTRL_FE, df) for dv in DVS}
    t4 = pd.concat([tidy(r, dv) for dv, r in main.items()])
    t4.round(4).to_csv(cfg.TABLES / "table4_fixed_effects.csv", index=False)
    print("\nTABLE 4 - fixed effects (promoter holding is absorbed by firm effects)\n", t4.round(4).to_string(index=False))

    # 95% CI, equivalence bounds (TOST at 5%) and minimum detectable effects for the adoption coefficient
    rows = []
    for dv, r in main.items():
        b, se = r.params[KEY], r.std_errors[KEY]
        rows.append(dict(outcome=dv, coef=b, se=se, p=r.pvalues[KEY], ci95_low=b - 1.96 * se, ci95_high=b + 1.96 * se,
                         equivalence_bound=abs(b) + Z_TOST * se, mde_80pct_power=MDE_FACTOR * se))
    bounds = pd.DataFrame(rows)
    bounds.round(4).to_csv(cfg.TABLES / "table4_effect_bounds.csv", index=False)
    print("\nEffect bounds (log outcomes: x100 = per cent)\n", bounds.round(4).to_string(index=False))

    # pooled OLS with industry and year dummies (ownership type is added if it is ever filled in)
    pooled = []
    for dv in DVS:
        d = df.dropna(subset=["industry", dv, "age_ln", "promoter_pct"]).copy()
        own = " + C(ownership_type)" if ("ownership_type" in d and d.ownership_type.notna().any()) else ""
        m = smf.ols(f"{dv} ~ {KEY} + size + age_ln + lev + promoter_pct{own} + C(industry) + C(fy_end)", data=d) \
            .fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.symbol)[0]})
        pooled.append(dict(dv=dv, coef=m.params[KEY], se=m.bse[KEY], p=m.pvalues[KEY], N=int(m.nobs), R2=m.rsquared))
    pooled = pd.DataFrame(pooled)
    pooled.round(4).to_csv(cfg.TABLES / "table4_pooled_ols.csv", index=False)
    print("\nPooled OLS (industry and year dummies)\n", pooled.round(4).to_string(index=False))

    # firm effects plus industry-by-year effects
    rows = []
    for dv in DVS:
        regs = [KEY] + CTRL_FE
        d = df[[dv] + regs + ["symbol", "fy_end", "industry"]].dropna().copy()
        d["ind_year"] = pd.factorize(d.industry + "_" + d.fy_end.astype(str))[0]
        d = d.set_index(["symbol", "fy_end"])
        r = PanelOLS(d[dv], d[regs], entity_effects=True, other_effects=d[["ind_year"]], drop_absorbed=True) \
            .fit(cov_type="clustered", cluster_entity=True)
        rows.append(dict(outcome=dv, coef=r.params[KEY], se=r.std_errors[KEY], p=r.pvalues[KEY], N=int(r.nobs),
                         industries=d.industry.nunique()))
    iy = pd.DataFrame(rows)
    iy.round(4).to_csv(cfg.TABLES / "table4_industry_year_fe.csv", index=False)
    print("\nFirm + industry-by-year effects\n", iy.round(4).to_string(index=False))

    cells = df.groupby(["industry", "fy_end"]).size().unstack(fill_value=0)
    cells["firms"] = df.groupby("industry").symbol.nunique()
    cells.to_csv(cfg.TABLES / "tableS5_industries.csv")


def boot_indirect(dep, data, B, seed=42):
    """Indirect effect a x b, resampling whole firms with replacement."""
    rng = np.random.default_rng(seed)
    d = data[[dep, KEY, "turnover"] + CTRL_FE + ["symbol", "fy_end"]].dropna()
    groups = {s: g for s, g in d.groupby("symbol")}
    firms = np.array(list(groups))
    draws = []
    for _ in range(B):
        samp = rng.choice(firms, len(firms), replace=True)
        bd = pd.concat([groups[s].assign(symbol=f"{s}_{i}") for i, s in enumerate(samp)])
        try:
            a = fe("turnover", [KEY] + CTRL_FE, bd).params[KEY]
            b = fe(dep, [KEY, "turnover"] + CTRL_FE, bd).params["turnover"]
            draws.append(a * b)
        except Exception:
            continue
    return np.array(draws)


def mediation(df, B):
    a_res = fe("turnover", [KEY] + CTRL_FE, df)
    rows = [dict(path="a: HRA -> turnover", outcome="turnover", coef=a_res.params[KEY],
                 se=a_res.std_errors[KEY], p=a_res.pvalues[KEY])]
    for dv in DVS:
        r = fe(dv, [KEY, "turnover"] + CTRL_FE, df)
        draws = boot_indirect(dv, df, B)
        lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) > 20 else (np.nan, np.nan)
        rows += [
            dict(path="b: turnover -> outcome", outcome=dv, coef=r.params["turnover"], se=r.std_errors["turnover"], p=r.pvalues["turnover"]),
            dict(path="c': direct effect of HRA", outcome=dv, coef=r.params[KEY], se=r.std_errors[KEY], p=r.pvalues[KEY]),
            dict(path="indirect a x b (95% bootstrap CI)", outcome=dv, coef=a_res.params[KEY] * r.params["turnover"],
                 se=np.nan, p=np.nan, ci_low=lo, ci_high=hi),
        ]
    t5 = pd.DataFrame(rows)
    t5.round(4).to_csv(cfg.TABLES / "table5_mediation.csv", index=False)
    print(f"\nTABLE 5 - mediation ({B} bootstrap draws)\n", t5.round(4).to_string(index=False))


def robustness(df):
    med = df["size"].median()
    specs = [
        ("Main: adoption score 0-3 (t-1)", "hra_score_l1", df),
        ("Any HR tech or analytics, 0/1 (t-1)", "hra_any_l1", df),
        ("Analytics-specific, 0/1 (t-1)", "hra_analytics_l1", df),
        ("Mention density per 100k words (t-1)", "hra_mention_density_l1", df),
        ("Ever disclosed by t-1, 0/1", "hra_ever_any_l1", df),
        ("Same-year score (no lag)", "hra_score", df),
        ("Placebo: score at t+1", "hra_score_f1", df),
        ("Excluding poor text extraction", "hra_score_l1", df[df.low_text_flag.fillna(0) == 0]),
        ("Small firms (below median size)", "hra_score_l1", df[df["size"] < med]),
        ("Large firms (above median size)", "hra_score_l1", df[df["size"] >= med]),
    ]
    rows = []
    for label, x, data in specs:
        for dv in DVS:
            try:
                r = fe(dv, [x] + CTRL_FE, data)
                rows.append(dict(spec=label, outcome=dv, coef=r.params[x], se=r.std_errors[x], p=r.pvalues[x], N=int(r.nobs)))
            except Exception:
                rows.append(dict(spec=label, outcome=dv, coef=np.nan, se=np.nan, p=np.nan, N=0))
    t6 = pd.DataFrame(rows)
    t6.round(4).to_csv(cfg.TABLES / "table6_robustness.csv", index=False)
    print("\nTABLE 6 - coefficient (p-value)")
    show = t6.assign(cell=t6.coef.map("{:.3f}".format) + " (" + t6.p.map("{:.2f}".format) + ")")
    print(show.pivot(index="spec", columns="outcome", values="cell").reindex([s[0] for s in specs])[DVS].to_string())
    alt = t6[~t6.spec.str.startswith("Main")]
    print(f"\nAlternative estimates significant at 10%: {int((alt.p < 0.10).sum())} of {len(alt)} "
          f"(smallest p = {alt.p.min():.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=300, help="bootstrap draws for the indirect effects")
    a = ap.parse_args()
    pd_display()
    cfg.ensure_dirs()
    df, _ = build_panel()
    print(df.groupby("fy_end").size().rename("firm-years").to_string())
    descriptives(df)
    main_models(df)
    mediation(df, a.bootstrap)
    robustness(df)
    print("\nTables saved in", cfg.rel(cfg.TABLES))


if __name__ == "__main__":
    main()
