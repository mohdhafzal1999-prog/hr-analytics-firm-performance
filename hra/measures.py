"""Adoption measures per company-year, built from the scored reports."""
import numpy as np
import pandas as pd

LOW_TEXT_WORDS = 20000   # reports with fewer words are flagged as poor text extraction


def build_adoption_index(reports_scored: pd.DataFrame) -> pd.DataFrame:
    """Add the alternative adoption measures used in the robustness checks.

    hra_score            0-3 score (main measure)
    hra_any              1 if score >= 1 (any HR technology or analytics)
    hra_analytics        1 if score >= 2 (analytics-specific)
    hra_mention_density  scored mentions per 100,000 words
    hra_ever_any         1 if the firm has disclosed (score >= 1) in this or any earlier year
    low_text_flag        1 if the report has fewer than 20,000 words of extractable text
    """
    rep = reports_scored.drop_duplicates(["symbol", "fy"]).copy()
    rep["fy_end"] = rep.fy.str.extract(r"FY(\d{4})")[0].astype(int) + 1
    rep["hra_any"] = (rep.hra_score >= 1).astype(int)
    rep["hra_analytics"] = (rep.hra_score >= 2).astype(int)
    rep["hra_mention_density"] = np.where(rep.words > 0, rep.n_mentions / rep.words.replace(0, np.nan) * 100000, np.nan)
    rep["low_text_flag"] = (rep.words < LOW_TEXT_WORDS).astype(int)
    rep = rep.sort_values(["symbol", "fy_end"])
    rep["hra_ever_any"] = rep.groupby("symbol").hra_any.cummax()
    rep["hra_ever_analytics"] = rep.groupby("symbol").hra_analytics.cummax()
    return rep
