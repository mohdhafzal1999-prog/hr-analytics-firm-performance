"""Step 11. How adoption scores change from year to year (Table S3 of the supplementary material).

The fixed-effects estimates are identified only by firms whose score changes, so this script
reports year-to-year transitions and firm-level patterns, both for all four fiscal years and for
the three lagged scores that enter the models (FY2021-22 to FY2023-24).

Outputs in results/tables/:
  tableS3_adoption_transitions.csv
  tableS3_firm_patterns_all_years.csv
  tableS3_firm_patterns_lagged_window.csv
  tableS3_adoption_dynamics.txt        (console log)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg   # noqa: E402
from hra.utils import Tee        # noqa: E402

LAG_WINDOW = [2021, 2022, 2023]   # start years of FY2021-22..FY2023-24 (the lagged scores)
NO_CHANGE = ["Never adopts (always 0)", "Constant adopter (same score every year)", "Only one scored year"]


def pattern(g):
    s = g.sort_values("y").hra_score.values
    if len(s) < 2:
        return "Only one scored year"
    if len(set(s)) == 1:
        return NO_CHANGE[0] if s[0] == 0 else NO_CHANGE[1]
    d = np.diff(s)
    if (d >= 0).all():
        return "Increases only"
    if (d <= 0).all():
        return "Decreases only"
    return "Goes up and down"


def summarise(df, label, say):
    p = df.groupby("symbol")[["y", "hra_score"]].apply(pattern)
    out = p.value_counts().rename("firms").to_frame()
    out["share"] = (out.firms / out.firms.sum()).map("{:.0%}".format)
    say(f"\nFirm-level adoption patterns, {label} ({p.size} firms):")
    say(out.to_string())
    ident = int((~p.isin(NO_CHANGE)).sum())
    say(f"  Firms with any change in score (these identify the fixed-effects estimate): "
        f"{ident} ({ident / p.size:.0%})")
    return out


def main():
    cfg.ensure_dirs()
    say = Tee()
    h = pd.read_csv(cfg.HRA_INDEX_CSV).dropna(subset=["hra_score"]).copy()
    h["hra_score"] = h.hra_score.astype(int)
    h["y"] = pd.to_numeric(h.fy.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    h = h.dropna(subset=["y"]).sort_values(["symbol", "y"]).drop_duplicates(["symbol", "y"])
    h["y"] = h.y.astype(int)

    say(f"Scored reports: {len(h)} | firms: {h.symbol.nunique()}")
    say("Reports per fiscal year:")
    say(h.groupby("fy").size().to_string())

    # 1. year-to-year transitions (consecutive years only)
    nxt = h[["symbol", "y", "hra_score"]].copy()
    nxt["y"] = nxt.y - 1
    nxt = nxt.rename(columns={"hra_score": "score_next"})
    t = h.merge(nxt, on=["symbol", "y"], how="inner").rename(columns={"hra_score": "score_now"})
    say(f"\nConsecutive-year pairs observed: {len(t)}")
    mat = pd.crosstab(t.score_now, t.score_next)
    mat.index.name, mat.columns.name = "score in year t (rows)", "score in year t+1 (columns)"
    say("\nTransition table (counts):")
    say(mat.to_string())
    t["change"] = np.sign(t.score_next - t.score_now)
    chg = t.change.map({1: "Increase", 0: "No change", -1: "Decrease"}).value_counts()
    say("\nYear-to-year changes:")
    for k in ["Increase", "No change", "Decrease"]:
        v = int(chg.get(k, 0))
        say(f"  {k}: {v} ({v / len(t):.0%})")
    mat.to_csv(cfg.TABLES / "tableS3_adoption_transitions.csv")

    # 2. firm-level patterns
    summarise(h, "all four fiscal years", say).to_csv(cfg.TABLES / "tableS3_firm_patterns_all_years.csv")
    summarise(h[h.y.isin(LAG_WINDOW)], "FY2021-22 to FY2023-24, the lagged scores used in the models",
              say).to_csv(cfg.TABLES / "tableS3_firm_patterns_lagged_window.csv")

    # 3. where the changes happen
    ch = t[t.change != 0].copy()
    ch["type"] = ch.score_now.astype(str) + " to " + ch.score_next.astype(str)
    say("\nMost common changes (score in t to score in t+1):")
    say(ch.type.value_counts().head(8).to_string())

    say.save(cfg.TABLES / "tableS3_adoption_dynamics.txt")
    print("\nSaved Table S3 files in", cfg.rel(cfg.TABLES))


if __name__ == "__main__":
    main()
