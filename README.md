# Does People Analytics Pay Off? HR Analytics Adoption and Firm Performance in India

Replication code and data for the paper of the same title (under review; author details
withheld for anonymous review).

The study text-mines the annual reports of non-financial NIFTY 500 companies for disclosure
of HR technology and HR analytics, scores each report from 0 to 3, and relates the
one-year-lagged score to ROA, Tobin's Q and revenue per employee in a firm and year
fixed-effects panel (348 firms, 980 firm-years, FY2022-23 to FY2024-25). Employee turnover
from the BRSR disclosures is tested as a mediator.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11+ (tested on 3.13)
pip install -r requirements.txt
./run_all.sh                                            # about 2 minutes
```

`run_all.sh` rebuilds every table and figure from the CSV files in `data/`. Outputs go to
`results/tables/` and `results/figures/` (a copy of the expected outputs is committed).

## Repository layout

```
hra/                    reusable code
  config.py             paths and study constants (one place)
  scoring.py            adoption dictionary, filters and the 0-3 scoring rule
  nse.py                NSE company list and annual-report download
  brsr.py               headcount and turnover parsing from BRSR tables
  measures.py           adoption measures per company-year
  panel.py              panel construction and fixed-effects helper
  validation.py         validation sample helpers (shuffling, relabel, second coder)
  utils.py              small helpers
scripts/                numbered pipeline, run in order
data/                   collected data (see data/README.md)
results/                tables and figures produced by the scripts
```

## Pipeline and where each result appears in the paper

| Step | Script | What it does | Paper |
|---|---|---|---|
| 1 | `01_collect_and_score_reports.py` | Downloads each annual report from NSE, scores it (0-3), keeps the matched sentences and BRSR text, deletes the PDF. Resumable. | Measurement |
| 2 | `02_check_missing_reports.py` | Lists reports that NSE lists but that could not be scored. | Sample |
| 3 | `03_fetch_financials_yfinance.py` | Financial and market data from Yahoo Finance. | Data |
| 4 | `04_extract_brsr.py` | Headcount and turnover from the BRSR tables. | Data |
| 5 | `05_build_financials.py` | Builds the analysis-ready `financials.csv`. | Data |
| 6 | `06_validation_sample.py` | Draws the 50-report validation sample. | Validation |
| 7 | `07_label_validation.py` | Terminal tool for manual coding (main, relabel, second coder). | Validation |
| 8 | `08_validation_results.py` | Precision, agreement, kappa, recall. | Validation section |
| 9 | `09_main_analysis.py` | Descriptives, fixed effects, effect bounds, pooled OLS, industry-by-year effects, mediation, robustness. | Tables 3-6, S1, S5 |
| 10 | `10_data_quality_checks.py` | Flags implausible financial rows; 13 data-quality re-estimates. | Robustness |
| 11 | `11_adoption_dynamics.py` | Year-to-year score transitions and firm patterns. | Table S3 |
| 12 | `12_sample_flow.py` | Sample flow and missing-report selection check. | Table S4, Limitations |
| 13 | `13_figures.py` | Figure 1, Figures S1-S2. | Figures |

Steps 1, 3 and 6 need internet access and take several hours in total; step 7 is manual.
Their outputs are already in `data/`, so steps 8-13 can be run straight away. Re-running steps
2, 4 and 5 (and step 1 with `--index-only`) on the shipped data reproduces the shipped files.

To collect the data again from scratch:

```bash
python scripts/01_collect_and_score_reports.py --self-test
python scripts/01_collect_and_score_reports.py --max-companies 100   # repeat until done
python scripts/02_check_missing_reports.py
python scripts/03_fetch_financials_yfinance.py
python scripts/04_extract_brsr.py
python scripts/05_build_financials.py
```

Set `HRA_DATA_DIR` and `HRA_RESULTS_DIR` to keep data and results outside the repository.
NSE and Yahoo Finance change their pages from time to time, so a fresh collection may not
match the shipped data exactly.

## The adoption score

`hra/scoring.py` holds the full dictionary. In short:

| Score | Meaning | Examples |
|---|---|---|
| 0 | no disclosure | |
| 1 | HR technology | HRMS / HRIS, SuccessFactors, Workday, digital HR platforms |
| 2 | HR analytics | people / workforce analytics, HR dashboards, attrition analytics |
| 3 | predictive HR analytics | attrition prediction, AI or machine learning used in HR (needs HR context within 100 characters) |

A report's score is the highest level found. A mention is excluded when training words
(course, programme, workshop, upskilling) or related-party wording appear within 70
characters of it. Matches within 150
characters are merged. Every matched sentence is saved to `data/collection/mentions.csv`
so the score can be audited.

## Notes on the estimates

* Fixed-effects models use `linearmodels.PanelOLS` with firm and year effects and standard
  errors clustered by firm. Promoter holding is a single snapshot per firm, so it is absorbed
  by the firm effects (the script prints a notice; this is expected).
* Mediation uses a firm-level bootstrap with 300 draws and seed 42, as in the paper. Use
  `--bootstrap 2000` for a smoother interval; the conclusions do not change.
* Script 10 rebuilds the panel directly from `financials.csv` with firm age as a control, as
  an independent check of the main estimate, so its baseline differs slightly from Table 4.
* Infosys is excluded because its Yahoo Finance figures could not be reconciled with its
  annual reports (`data/financials/needs_manual_fill.csv`).

## Data sources and licence

* Annual reports and BRSR disclosures: National Stock Exchange of India. The PDFs are not
  redistributed; only derived scores, matched sentences and parsed numbers are kept.
* Financial and market data: Yahoo Finance via `yfinance`. Yahoo's terms restrict
  redistribution; check them before publishing `data/financials/financials_yfinance.csv`
  and `data/financials/financials.csv`, or remove those files and rebuild them with steps 3-5.

Code is released under the MIT licence (see `LICENSE`).

## Citation

Citation details will be added after review.
