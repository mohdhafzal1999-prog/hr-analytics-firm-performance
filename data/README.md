# Data dictionary

All money values are in Rs crore (1 crore = 10 million). `fy` is the fiscal year as
`FY2022-23`; `fy_end` is the calendar year in which it ends (2023). `symbol` is the NSE ticker.

## collection/ (step 1-2)

| File | One row per | Main columns |
|---|---|---|
| `companies_full.csv` | non-financial NIFTY 500 company, in the random visiting order | `symbol`, `company`, `industry`, `ISIN Code` |
| `company_status.csv` | company visit | `status` (done / partial / skipped), `years_found` |
| `report_log.csv` | download attempt | `status` (ok / failed), `detail` (reason) |
| `reports_scored.csv` | scored annual report | `pages`, `words`, `n_mentions` (counted), `n_flagged` (excluded), `hra_score` (0-3) |
| `mentions.csv` | matched sentence (max 15 per report) | `level`, `terms`, `flagged`, `flag_reason`, `text` |
| `brsr_candidates.csv` | BRSR text window | `kind` (turnover / employees / workers), `page`, `window`, `numbers` |
| `hra_index_full.csv` | company-year | `hra_score`, `hra_any` (score >= 1), `hra_analytics` (score >= 2), `hra_mention_density` (per 100k words), `low_text_flag` (< 20,000 words), `hra_ever_any`, `hra_ever_analytics` |
| `missing_reports.csv` | company-year listed on NSE but not scored | `have` (years scored) |

## financials/ (steps 3-5)

| File | Contents |
|---|---|
| `financials_yfinance.csv` | Yahoo Finance download: `total_assets`, `total_debt`, `pat`, `revenue`, `market_cap` (31 March), `listing_year`, `insiders_pct_snapshot` |
| `financials_yfinance_log.csv` | download log per company |
| `brsr_extracted.csv` | parsed BRSR headcount (`employees_total`, `workers_total`) and permanent-employee turnover (`turnover_male`, `turnover_female`, `turnover_total`, `turnover_conf`) |
| `brsr_manual_check.csv` | 15-row sample for checking the parser by hand |
| `needs_manual_fill.csv` | firms blanked because their Yahoo figures were wrongly scaled |
| `financials.csv` | **analysis file**: `industry`, `ownership_type`, `promoter_pct`, `inc_year`, `total_assets`, `total_debt`, `market_cap`, `pat`, `revenue`, `employees`, `turnover_pct` |

Variables built from `financials.csv` in `hra/panel.py`:

| Variable | Definition |
|---|---|
| `roa` | PAT / total assets x 100 |
| `ln_tobinq` | ln((market cap + total debt) / total assets) |
| `ln_rev_per_emp` | ln(revenue in rupees / employees) |
| `turnover` | turnover of permanent employees, % (BRSR) |
| `size` | ln(total assets) |
| `age_ln` | ln(1 + years since the first year of Yahoo price history), a rough age proxy |
| `lev` | total debt / total assets |
| `hra_score_l1` | adoption score in the previous fiscal year |

The variables listed in `WINSORISE` in `hra/panel.py` are winsorised at the 1st and 99th percentiles.

## validation/ (steps 6-8)

| File | Contents |
|---|---|
| `validation_reports.csv` / `_labelled.csv` | 50 sampled reports: code score, `manual_score`, `coder2_score` |
| `validation_mentions.csv` / `_labelled.csv` | matched sentences in the 35 scored reports, `genuine` (1/0) |
| `zero_score_hints.csv` | pages flagged by a wider keyword search in the 15 score-0 reports |
| `relabel_answers.csv` | blind relabelling by the same coder (27 items) |
| `coder2_answers.csv` | independent second coder (20 reports) |

The PDFs themselves are not included (`data/validation/pdfs/` is ignored by git).
