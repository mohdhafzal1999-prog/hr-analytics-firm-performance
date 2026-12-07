"""Step 8. Agreement statistics for the manual validation (reported in 'Construction and
validation of the adoption score').

  1. Share of matched sentences that are genuine (Wilson 95% CI).
  2. Code score vs manual score: exact agreement, within one level, quadratically weighted
     kappa, and precision / recall for classifying adopters (score >= 1).
  3. Blind relabelling by the same coder (relabel_answers.csv).
  4. Independent second coder (coder2_answers.csv), also compared with the code score.
Output: results/tables/validation_summary.txt
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg          # noqa: E402
from hra import validation as V      # noqa: E402
from hra.utils import Tee, wilson    # noqa: E402


def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")


def main():
    cfg.ensure_dirs()
    say = Tee()
    rep, men = V.load_labelled()

    say("=" * 70 + "\n1. MATCHED SENTENCES\n" + "=" * 70)
    m = men.dropna(subset=["genuine"])
    k, n = int(m.genuine.sum()), len(m)
    lo, hi = wilson(k, n)
    say(f"Genuine: {k}/{n} = {k / max(n, 1):.0%} (95% Wilson CI {lo:.0%} to {hi:.0%})")

    say("\n" + "=" * 70 + "\n2. CODE SCORE vs MANUAL SCORE (reports)\n" + "=" * 70)
    r = rep.dropna(subset=["manual_score", "hra_score"]).copy()
    r["manual_score"] = r.manual_score.astype(int)
    r["hra_score"] = r.hra_score.astype(int)
    say(f"Reports scored by hand: {len(r)} of {len(rep)}")
    say(pd.crosstab(r.hra_score, r.manual_score, rownames=["code"], colnames=["manual"], margins=True).to_string())
    say(f"Exact agreement: {(r.hra_score == r.manual_score).mean():.0%} | "
        f"within one level: {((r.hra_score - r.manual_score).abs() <= 1).mean():.0%}")
    say(f"Weighted kappa (quadratic): {qwk(r.hra_score, r.manual_score):.2f}")
    ca, ma = r.hra_score >= 1, r.manual_score >= 1
    tp, fp, fn = int((ca & ma).sum()), int((ca & ~ma).sum()), int((~ca & ma).sum())
    say(f"Adopters (score >= 1): precision {tp}/{tp + fp} = {tp / max(tp + fp, 1):.0%}, "
        f"recall {tp}/{tp + fn} = {tp / max(tp + fn, 1):.0%}")
    z = r[r.hra_score == 0]
    say(f"Missed adopters among code-score-0 reports: {int((z.manual_score >= 1).sum())}/{len(z)} "
        f"= {(z.manual_score >= 1).mean():.0%}")

    if cfg.RELABEL_CSV.exists():
        say("\n" + "=" * 70 + "\n3. BLIND RELABELLING BY THE SAME CODER\n" + "=" * 70)
        ans = pd.read_csv(cfg.RELABEL_CSV).set_index("item").answer.to_dict()
        rows = []
        for i, (kind, ix) in enumerate(V.relabel_items(rep, men), 1):
            if i in ans:
                earlier = men.loc[ix, "genuine"] if kind == "S" else rep.loc[ix, "manual_score"]
                rows.append((kind, int(earlier), ans[i]))
        d = pd.DataFrame(rows, columns=["kind", "earlier", "new"])
        s, rr = d[d.kind == "S"], d[d.kind == "R"]
        say(f"Items relabelled: {len(d)} ({len(s)} sentences, {len(rr)} reports); identical: {int((d.earlier == d.new).sum())}")
        if len(rr):
            say(f"Reports: weighted kappa {qwk(rr.earlier, rr.new):.2f}")

    if cfg.CODER2_CSV.exists():
        say("\n" + "=" * 70 + "\n4. SECOND, INDEPENDENT CODER\n" + "=" * 70)
        ans = pd.read_csv(cfg.CODER2_CSV).set_index("item").answer.to_dict()
        rows = [(int(rep.loc[ix, "manual_score"]), ans[i], int(rep.loc[ix, "hra_score"]))
                for i, ix in enumerate(V.coder2_items(rep), 1) if i in ans]
        d = pd.DataFrame(rows, columns=["original", "coder2", "code"])
        say(f"Reports scored by both coders: {len(d)}")
        say(pd.crosstab(d.original, d.coder2, margins=True).to_string())
        say(f"Exact agreement: {int((d.original == d.coder2).sum())}/{len(d)} = {(d.original == d.coder2).mean():.0%} | "
            f"within one level: {((d.original - d.coder2).abs() <= 1).mean():.0%}")
        say(f"Weighted kappa: {qwk(d.original, d.coder2):.2f} | unweighted kappa: {cohen_kappa_score(d.original, d.coder2):.2f}")
        say(f"Weighted kappa, second coder vs code score: {qwk(d.code, d.coder2):.2f}")

    out = cfg.TABLES / "validation_summary.txt"
    say.save(out)
    print("\nSaved", cfg.rel(out))


if __name__ == "__main__":
    main()
