"""Step 13. Figures.

  figure1_adoption_trend.png         Figure 1   share of reports disclosing HR technology / analytics
  figureS1_score_distribution.png    Figure S1  adoption score distribution by fiscal year
  figureS2_robustness_tstats.png     Figure S2  t-statistic of the adoption coefficient, 30 estimates

Figure S2 reads results/tables/table6_robustness.csv, so run script 09 first.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg     # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
OUTCOME_NAMES = {"roa": "ROA", "ln_tobinq": "ln Tobin's Q", "ln_rev_per_emp": "ln Revenue per employee"}
SCORE_LABELS = {0: "0 none", 1: "1 HR technology", 2: "2 HR analytics", 3: "3 predictive analytics"}


def figure1(hra, fys):
    g = hra.groupby("fy").hra_score
    any_ = g.apply(lambda s: (s >= 1).mean() * 100).reindex(fys)
    anal = g.apply(lambda s: (s >= 2).mean() * 100).reindex(fys)
    n = g.size().reindex(fys)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(fys, any_, marker="o", label="HR technology or analytics (score 1 or more)")
    ax.plot(fys, anal, marker="s", label="HR analytics (score 2 or more)")
    for x, y, k in zip(fys, any_, n):
        ax.annotate(f"{y:.0f}%\n(n={k})", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_ylabel("Share of annual reports (%)")
    ax.set_ylim(0, max(any_.max() * 1.35, 10))
    ax.set_title("Figure 1. Disclosure of HR technology and analytics, NIFTY 500")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def figure_s1(hra, fys):
    dist = pd.crosstab(hra.fy, hra.hra_score, normalize="index").reindex(fys) * 100
    dist = dist.reindex(columns=[0, 1, 2, 3], fill_value=0.0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bottom = np.zeros(len(dist))
    for c in [0, 1, 2, 3]:
        ax.bar(dist.index, dist[c], bottom=bottom, label=SCORE_LABELS[c])
        bottom += dist[c].values
    ax.set_ylabel("Share of annual reports (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Figure S1. Adoption score by fiscal year")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def figure_s2(rob):
    rob = rob.assign(t=rob.coef / rob.se)
    specs = list(dict.fromkeys(rob.spec))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, (o, nm) in zip(axes, OUTCOME_NAMES.items()):
        d = rob[rob.outcome == o].set_index("spec").reindex(specs)
        ax.axvspan(-1.96, 1.96, alpha=0.12)
        ax.axvline(0, linewidth=0.8)
        ax.scatter(d.t, range(len(specs)), zorder=3)
        ax.set_title(nm)
        ax.set_xlabel("t-statistic")
        ax.set_xlim(-4, 4)
    axes[0].set_yticks(range(len(specs)))
    axes[0].set_yticklabels(specs, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Figure S2. Adoption coefficient across specifications "
                 "(shaded band = not significant at 5%)", fontsize=10)
    fig.tight_layout()
    return fig, rob.t.abs().max(), len(rob)


def main():
    cfg.ensure_dirs()
    hra = pd.read_csv(cfg.HRA_INDEX_CSV).dropna(subset=["hra_score"])
    hra["hra_score"] = hra.hra_score.astype(int)
    fys = sorted(hra.fy.unique())

    figure1(hra, fys).savefig(cfg.FIGURES / "figure1_adoption_trend.png", dpi=300)
    figure_s1(hra, fys).savefig(cfg.FIGURES / "figureS1_score_distribution.png", dpi=300)
    rob_path = cfg.TABLES / "table6_robustness.csv"
    if rob_path.exists():
        fig, tmax, n = figure_s2(pd.read_csv(rob_path))
        fig.savefig(cfg.FIGURES / "figureS2_robustness_tstats.png", dpi=300)
        print(f"Largest absolute t-statistic across all {n} estimates: {tmax:.2f}")
    else:
        print("Skipping Figure S2: run scripts/09_main_analysis.py first.")
    print("Figures saved in", cfg.rel(cfg.FIGURES))


if __name__ == "__main__":
    main()
