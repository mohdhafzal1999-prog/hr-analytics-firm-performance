"""Shared pieces of the manual validation of the adoption score.

Item orders are drawn with fixed seeds, so the saved answer files in data/validation/
(relabel_answers.csv, coder2_answers.csv) always refer to the same items.
"""
import numpy as np
import pandas as pd

from . import config as cfg

GUIDE = ("Score the highest level the report says the COMPANY ITSELF uses or builds:\n"
         "  0 = nothing\n"
         "  1 = HR technology (HRMS/HCM platform, named HR vendor, AI recruitment, digital HR tool)\n"
         "  2 = HR/people analytics tool, team, dashboard or roadmap\n"
         "  3 = predictive or advanced people analytics\n"
         "Not counted: course topics, vendors in related-party tables, plant or customer analytics,\n"
         "vague 'digitalisation'. If torn between two levels, choose the lower one.")
SENTENCE_QUESTION = ("Does this sentence say the company ITSELF uses or builds HR technology or HR analytics?\n"
                     "(Not a training course topic, not a vendor in a related-party table, not plant or customer analytics.)")

SEED_ORDER = 7        # blind, shuffled labelling order (Part 1 sentences, Part 2 reports)
SEED_RELABEL = 21     # blind relabelling by the same coder, without AI assistance
SEED_CODER2 = 99      # 20 reports for the independent second coder
# Positions (1-based, in the shuffled order) of the items for which answers had been
# suggested in an early round; all of them are included in the relabelling check.
RELABEL_SENTENCE_POS = (1, 6, 7, 9, 11)
RELABEL_REPORT_POS = (2, 3)
RELABEL_EXTRA_REPORTS = 20
N_CODER2 = 20


def load_labelled():
    rep = pd.read_csv(cfg.VAL_REPORTS_LABELLED_CSV if cfg.VAL_REPORTS_LABELLED_CSV.exists() else cfg.VAL_REPORTS_CSV)
    men = pd.read_csv(cfg.VAL_MENTIONS_LABELLED_CSV if cfg.VAL_MENTIONS_LABELLED_CSV.exists() else cfg.VAL_MENTIONS_CSV)
    if "manual_score" not in rep:
        rep["manual_score"] = np.nan
    if "genuine" not in men:
        men["genuine"] = np.nan
    rep["manual_score"] = pd.to_numeric(rep.manual_score, errors="coerce")
    men["genuine"] = pd.to_numeric(men.genuine, errors="coerce")
    return rep, men


def shuffled_orders(rep, men):
    rng = np.random.default_rng(SEED_ORDER)
    men_order = [int(i) for i in rng.permutation(len(men))]
    rep_order = [int(i) for i in rng.permutation(len(rep))]
    return men_order, rep_order


def relabel_items(rep, men):
    """27 items: 5 sentences and 22 reports, in a mixed order. Returns [('S'|'R', row index)]."""
    men_order, rep_order = shuffled_orders(rep, men)
    sent_ix = [men_order[p - 1] for p in RELABEL_SENTENCE_POS]
    rep_fixed = [rep_order[p - 1] for p in RELABEL_REPORT_POS]
    pool = [i for i in rep.index[rep.manual_score.notna()] if i not in rep_fixed]
    rng = np.random.default_rng(SEED_RELABEL)
    picks = [int(i) for i in rng.choice(pool, size=RELABEL_EXTRA_REPORTS, replace=False)]
    items = [("S", i) for i in sent_ix] + [("R", i) for i in rep_fixed + picks]
    return [items[k] for k in rng.permutation(len(items))]


def coder2_items(rep):
    pool = list(rep.index[rep.manual_score.notna()])
    rng = np.random.default_rng(SEED_CODER2)
    return [int(i) for i in rng.choice(pool, size=min(N_CODER2, len(pool)), replace=False)]


def evidence_text(sym, fy, men_src, hints, for_coder2=False):
    """What the coder reads for one report: the matched sentences, or wider-search hints."""
    ms = men_src[(men_src.symbol == sym) & (men_src.fy == fy)].sort_values("page")
    lines = []
    if len(ms):
        lines.append("Sentences found in this report by keyword search:" if for_coder2
                     else "Sentences the code matched in this report:")
        for _, r in ms.head(10).iterrows():
            lines.append(f"  [page {int(r.page)}] {r.text}\n")
    else:
        hs = hints[(hints.symbol == sym) & (hints.fy == fy)]
        if len(hs):
            lines.append("A wider keyword search found these places - read them:")
            for _, r in hs.iterrows():
                lines.append(f"  [page {int(r.page)}, {r.kind}] {r.text}\n")
        else:
            lines.append("Keyword searches found nothing in this report. Open the PDF and search it "
                         "(HRMS, HRIS, analytics, SuccessFactors, digital HR) before scoring, or skip it.")
    return "\n".join(lines)
