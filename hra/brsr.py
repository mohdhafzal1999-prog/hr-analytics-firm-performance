"""Parse employee headcount and turnover from the BRSR text windows saved in step 1.

BRSR Section A, IV-20 gives employees (D + E) and workers (F + G); Section A, IV-22 gives the
turnover rate of permanent employees as male / female / total for the current year and the
two previous years.
"""
import re

import numpy as np
import pandas as pd

from .config import fy_end

ROW = re.compile(r"permanent\s+employees\b(?!\s+and\s+workers)(?!\s+means)", re.I)
RUN = re.compile(r"[\s:*\-–]*((?:\d+(?:\.\d+)?\s*%?[\s*\-–,]*){3,12})")
MAX_EMPLOYEES = 1_500_000


def parse_employees(numbers):
    """First number after 'Total employees (D + E)', if plausible."""
    first = str(numbers).split("|")[0].strip().replace(",", "")
    try:
        v = float(first)
    except ValueError:
        return np.nan
    return v if 1 <= v <= MAX_EMPLOYEES else np.nan


def parse_workers(window):
    """'Total workers (F + G)' from the same table; 0 when reported as NA / nil / dash."""
    w = " ".join(str(window).split())
    m = re.search(r"total\s+workers\s*\(\s*f\s*\+\s*g\s*\)\s*[:\-]?\s*([\d,]+|na|n\.a\.?|nil|-+|–)", w, re.I)
    if not m:
        return np.nan
    t = m.group(1)
    return float(t.replace(",", "")) if re.match(r"[\d,]+$", t) else 0.0


def parse_turnover(window):
    """(male, female, total, previous-year total, confidence) or None.

    Confidence is 'high' when the total lies between the male and female rates, as it must.
    """
    w = " ".join(str(window).split())
    for m in ROW.finditer(w):
        mm = RUN.match(w[m.end(): m.end() + 160])
        if mm:
            t = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", mm.group(1))]
            if len(t) >= 3 and all(0 <= x <= 100 for x in t[:3]):
                male, female, total = t[:3]
                prev_total = t[5] if len(t) >= 6 and 0 <= t[5] <= 100 else np.nan
                ok = (min(male, female) - 0.05) <= total <= (max(male, female) + 0.05)
                return male, female, total, prev_total, ("high" if ok else "low")
    return None


def extract(candidates: pd.DataFrame) -> pd.DataFrame:
    """One row per company-year with headcount, workforce and turnover."""
    rows = []
    for (sym, fy), g in candidates.groupby(["symbol", "fy"]):
        g = g.sort_values("page")
        row = dict(symbol=sym, fy=fy, fy_end=fy_end(fy))
        emp = g[g.kind == "employees"]
        vals = [(parse_employees(r.numbers), r) for _, r in emp.iterrows()]
        vals = [(v, r) for v, r in vals if pd.notna(v)]
        if vals:
            v0, r0 = max(vals, key=lambda x: x[0])   # the table with ALL employees is the largest
            row["employees_total"] = v0
            row["workers_total"] = parse_workers(r0.window)
            row["employees_candidates_agree"] = len({v for v, _ in vals}) == 1
            row["page_employees"] = int(r0.page)
        for _, r in g[g.kind == "turnover"].iterrows():
            res = parse_turnover(r.window)
            if res:
                row.update(turnover_male=res[0], turnover_female=res[1], turnover_total=res[2],
                           turnover_prev_total=res[3], turnover_conf=res[4], page_turnover=int(r.page))
                break
        rows.append(row)
    ex = pd.DataFrame(rows)
    for c in ["employees_total", "workers_total", "turnover_total", "turnover_prev_total", "turnover_male",
              "turnover_female", "turnover_conf", "page_employees", "page_turnover"]:
        if c not in ex:
            ex[c] = np.nan

    # A headcount far from the same company's other years (less than half or more than
    # double its median, with 3 years observed) is probably a misreading: set it to missing.
    ex = ex.sort_values(["symbol", "fy_end"]).reset_index(drop=True)
    med = ex.groupby("symbol").employees_total.transform("median")
    cnt = ex.groupby("symbol").employees_total.transform("count")
    ratio = ex.employees_total / med
    suspect = (cnt >= 3) & ((ratio < 0.5) | (ratio > 2))
    ex.loc[suspect, ["employees_total", "workers_total"]] = np.nan
    ex.attrs["n_suspect"] = int(suspect.sum())

    ex["workforce"] = ex.employees_total + ex.workers_total.fillna(0)   # employees plus workers
    ex["workers_found"] = ex.workers_total.notna()
    return ex
