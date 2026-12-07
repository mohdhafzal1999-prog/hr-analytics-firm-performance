"""Paths and study-wide constants.

Every script imports its paths from here, so the folder layout is defined in one place.
By default everything lives inside the repository; set the environment variable
HRA_DATA_DIR to keep data somewhere else (for example on a mounted Google Drive).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HRA_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("HRA_RESULTS_DIR", ROOT / "results"))

# --- data folders -------------------------------------------------------------
COLLECTION = DATA / "collection"   # step 1: annual reports downloaded, scored, logged
FINANCIALS = DATA / "financials"   # steps 3-5: Yahoo Finance + BRSR workforce data
VALIDATION = DATA / "validation"   # step 6-8: manual validation of the adoption score
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# step 1 outputs
COMPANIES_CSV = COLLECTION / "companies_full.csv"        # non-financial NIFTY 500 list, fixed random order
REPORTS_SCORED_CSV = COLLECTION / "reports_scored.csv"   # one row per scored annual report
MENTIONS_CSV = COLLECTION / "mentions.csv"               # matched sentences (audit trail)
BRSR_CANDIDATES_CSV = COLLECTION / "brsr_candidates.csv" # raw text windows around BRSR tables
REPORT_LOG_CSV = COLLECTION / "report_log.csv"           # one row per download attempt
COMPANY_STATUS_CSV = COLLECTION / "company_status.csv"   # one row per company visit
HRA_INDEX_CSV = COLLECTION / "hra_index_full.csv"        # adoption measures per company-year
MISSING_REPORTS_CSV = COLLECTION / "missing_reports.csv"

# steps 3-5 outputs
YF_CSV = FINANCIALS / "financials_yfinance.csv"
YF_LOG_CSV = FINANCIALS / "financials_yfinance_log.csv"
BRSR_EXTRACTED_CSV = FINANCIALS / "brsr_extracted.csv"
BRSR_CHECK_CSV = FINANCIALS / "brsr_manual_check.csv"
NEEDS_MANUAL_FILL_CSV = FINANCIALS / "needs_manual_fill.csv"
FINANCIALS_CSV = FINANCIALS / "financials.csv"           # analysis-ready firm-year file

# steps 6-8 outputs
VAL_REPORTS_CSV = VALIDATION / "validation_reports.csv"
VAL_MENTIONS_CSV = VALIDATION / "validation_mentions.csv"
VAL_REPORTS_LABELLED_CSV = VALIDATION / "validation_reports_labelled.csv"
VAL_MENTIONS_LABELLED_CSV = VALIDATION / "validation_mentions_labelled.csv"
ZERO_HINTS_CSV = VALIDATION / "zero_score_hints.csv"
RELABEL_CSV = VALIDATION / "relabel_answers.csv"
CODER2_CSV = VALIDATION / "coder2_answers.csv"
VAL_PDF_DIR = VALIDATION / "pdfs"                        # not committed (see .gitignore)

# --- study design ---------------------------------------------------------------
# Annual reports are collected for four fiscal years so that each of the three outcome
# years (FY2022-23 to FY2024-25) has a one-year-lagged adoption score.
FY_WANTED = ["FY2021-22", "FY2022-23", "FY2023-24", "FY2024-25"]
OUTCOME_FY_ENDS = [2023, 2024, 2025]
BRSR_FIRST_FY = "FY2022-23"   # BRSR became mandatory for the top 1,000 listed firms from FY2022-23
MIN_YEARS = 2                 # companies with fewer of the wanted years on NSE are skipped
RANDOM_STATE = 7              # order in which companies are visited (keeps partial runs representative)

# Six firm-years dominated by one-off gains or non-operating income, identified by checking
# the companies' own filings (used in the data-quality robustness checks).
ONE_OFF_FIRM_YEARS = {("IRB", 2025), ("ITC", 2025), ("ASTERDM", 2025),
                      ("MMTC", 2024), ("MMTC", 2025), ("NSLNISP", 2023)}
# Firms whose Yahoo Finance revenue deviated from reported consolidated revenue.
REVENUE_PROBLEM_FIRMS = {"VEDL", "ITC", "IRB"}


def fy_end(fy: str) -> int:
    """'FY2022-23' -> 2023 (the calendar year in which the fiscal year ends)."""
    return int(fy[2:6]) + 1


def ensure_dirs() -> None:
    for p in (COLLECTION, FINANCIALS, VALIDATION, TABLES, FIGURES):
        p.mkdir(parents=True, exist_ok=True)


def rel(path) -> str:
    """Path relative to the repository when possible (for tidy log messages)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)
