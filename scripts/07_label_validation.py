"""Step 7. Label the validation sample in the terminal (answers are saved after every item).

Modes
  main     Part 1: is each matched sentence genuine (1/0)?  Part 2: your own 0-3 score for each
           of the 50 reports. Items are shown in a shuffled order, so you cannot tell which
           reports the code scored. Saves validation_*_labelled.csv.
  relabel  Blind relabelling of 27 items (5 sentences, 22 reports) by the same coder, to check
           that earlier labels are reproducible. Saves relabel_answers.csv.
  coder2   20 randomly drawn reports scored by an independent second coder who has not seen
           any earlier score. Saves coder2_answers.csv.

Keys: a label, s = skip, b = back, q = quit (everything is saved). Run again to continue.
Then run scripts/08_validation_results.py.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hra import config as cfg          # noqa: E402
from hra import validation as V      # noqa: E402


def ask(prompt, valid):
    while True:
        a = input(prompt).strip().lower()
        if a in valid:
            return a


def load_hints():
    if cfg.ZERO_HINTS_CSV.exists():
        return pd.read_csv(cfg.ZERO_HINTS_CSV)
    return pd.DataFrame(columns=["symbol", "fy", "page", "kind", "text"])


def label_main():
    rep, men = V.load_labelled()
    men_src, hints = pd.read_csv(cfg.VAL_MENTIONS_CSV), load_hints()
    men_order, rep_order = V.shuffled_orders(rep, men)

    def save():
        rep.to_csv(cfg.VAL_REPORTS_LABELLED_CSV, index=False)
        men.to_csv(cfg.VAL_MENTIONS_LABELLED_CSV, index=False)

    for part, order, df, col, valid in [(1, men_order, men, "genuine", {"0", "1"}),
                                        (2, rep_order, rep, "manual_score", {"0", "1", "2", "3"})]:
        pos = 0
        while pos < len(order):
            ix = order[pos]
            if pd.notna(df.loc[ix, col]) and not getattr(label_main, "revisit", False):
                pos += 1
                continue
            r = df.loc[ix]
            print("\n" + "-" * 78)
            print(f"PART {part} - item {pos + 1} of {len(order)} | sentences done {int(men.genuine.notna().sum())}/{len(men)}"
                  f" | reports done {int(rep.manual_score.notna().sum())}/{len(rep)}")
            if part == 1:
                print(f"{r.symbol} {r.fy}, page {int(r.page)}\n\n{r.text}\n\n{V.SENTENCE_QUESTION}")
                a = ask("1 = genuine, 0 = not genuine, s/b/q: ", valid | {"s", "b", "q"})
            else:
                print(f"{r.symbol} {r.fy}\n\n{V.GUIDE}\n\n{V.evidence_text(r.symbol, r.fy, men_src, hints)}")
                a = ask("0-3 = your score, s/b/q: ", valid | {"s", "b", "q"})
            if a == "q":
                save()
                return
            if a == "s":
                pos += 1
            elif a == "b":
                pos = max(0, pos - 1)
                label_main.revisit = True
                continue
            else:
                df.loc[ix, col] = int(a)
                save()
                pos += 1
            label_main.revisit = False
    print("\nAll items labelled.")


def label_answers(kind):
    rep, men = V.load_labelled()
    men_src, hints = pd.read_csv(cfg.VAL_MENTIONS_CSV), load_hints()
    if kind == "relabel":
        items, path = V.relabel_items(rep, men), cfg.RELABEL_CSV
    else:
        items, path = [("R", i) for i in V.coder2_items(rep)], cfg.CODER2_CSV
    ans = pd.read_csv(path).set_index("item").answer.to_dict() if path.exists() else {}
    print("Answer on your own judgement, without looking at any earlier score.\n" + V.GUIDE)
    for n, (k, i) in enumerate(items, 1):
        if n in ans:
            continue
        print("\n" + "-" * 78 + f"\nITEM {n} of {len(items)}")
        if k == "S":
            r = men.loc[i]
            print(f"(sentence) {r.symbol} {r.fy}, page {int(r.page)}\n\n{r.text}\n\n{V.SENTENCE_QUESTION}")
            a = ask("1 = yes, 0 = no, s = skip, q = quit: ", {"0", "1", "s", "q"})
        else:
            r = rep.loc[i]
            print(f"(report) {r.symbol} {r.fy}\n\n{V.evidence_text(r.symbol, r.fy, men_src, hints, for_coder2=kind == 'coder2')}")
            a = ask("0-3 = score, s = skip, q = quit: ", {"0", "1", "2", "3", "s", "q"})
        if a == "q":
            break
        if a != "s":
            ans[n] = int(a)
            pd.DataFrame({"item": list(ans), "answer": list(ans.values())}).to_csv(path, index=False)
    print(f"\n{len(ans)}/{len(items)} answered; saved {cfg.rel(path)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["main", "relabel", "coder2"])
    a = ap.parse_args()
    label_main() if a.mode == "main" else label_answers(a.mode)


if __name__ == "__main__":
    main()
