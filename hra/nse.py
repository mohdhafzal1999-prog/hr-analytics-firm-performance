"""Helpers for the NSE annual-reports service and the NIFTY 500 constituent list.

NSE can block or change this service without notice. Keep the pauses between requests
and check the exchange's terms of use before downloading in bulk.
"""
import io
import random
import time
import zipfile

import pandas as pd
import requests

LIST_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
REPORTS_API = "https://www.nseindia.com/api/annual-reports?index=equities&symbol={symbol}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-annual-reports",
}
PAUSE = (2.0, 4.0)   # random pause in seconds between requests


def pause(lo_hi=PAUSE):
    time.sleep(random.uniform(*lo_hi))


def new_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get("https://www.nseindia.com", timeout=30)   # sets the cookies the API expects
    return s


def nonfinancial_nifty500(fallback_csv=None, random_state=7):
    """Non-financial NIFTY 500 companies in a fixed random order.

    If the list cannot be downloaded, save ind_nifty500list.csv from the NSE website and
    pass its path as fallback_csv.
    """
    try:
        r = requests.get(LIST_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        n500 = pd.read_csv(io.StringIO(r.text))
    except Exception as ex:
        if not fallback_csv:
            raise RuntimeError(f"Could not download the NIFTY 500 list ({ex}); pass --nifty500-csv") from ex
        n500 = pd.read_csv(fallback_csv)
    n500.columns = [c.strip() for c in n500.columns]
    n500 = n500.rename(columns={"Company Name": "company", "Industry": "industry", "Symbol": "symbol"})
    comp = n500[~n500.industry.str.contains("financ|bank|insurance", case=False, na=False)].copy()
    comp = comp[~comp.symbol.str.upper().str.contains("DUMMY")]          # NSE placeholder symbols
    comp = comp.sample(frac=1, random_state=random_state).reset_index(drop=True)
    keep = [c for c in ["symbol", "company", "industry", "ISIN Code"] if c in comp.columns]
    return comp[keep]


def get_report_links(session, symbol, fy_wanted):
    """{'FY2022-23': url, ...} for the fiscal years in fy_wanted (first link per year)."""
    r = session.get(REPORTS_API.format(symbol=requests.utils.quote(symbol)), timeout=30)
    r.raise_for_status()
    out = {}
    for item in r.json().get("data", []):
        try:
            f, t = int(item["fromYr"]), int(item["toYr"])
        except Exception:
            continue
        fy = f"FY{f}-{str(t)[-2:]}"
        if fy in fy_wanted and item.get("fileName") and fy not in out:
            out[fy] = item["fileName"]
    return out


def candidate_urls(url):
    """NSE's main host first, then its older host (which often has the complete file)."""
    urls = [url]
    if "nsearchives.nseindia.com" in url:
        urls.append(url.replace("nsearchives.nseindia.com", "archives.nseindia.com"))
    return urls


def fetch_pdf(session, url, dest, tries=3):
    """Download a PDF (or a ZIP holding PDFs; the largest is kept). Returns (ok, detail)."""
    last = ""
    for k in range(tries):
        try:
            r = session.get(url, timeout=180)
            if r.status_code == 200:
                content = r.content
                if content[:4] == b"PK\x03\x04":
                    z = zipfile.ZipFile(io.BytesIO(content))
                    pdfs = [i for i in z.infolist() if i.filename.lower().endswith(".pdf")]
                    if not pdfs:
                        return False, "zip without pdf"
                    content = z.read(max(pdfs, key=lambda i: i.file_size))
                if content[:4] != b"%PDF":
                    return False, "not a pdf (blocked or expired link)"
                with open(dest, "wb") as fh:
                    fh.write(content)
                return True, f"{len(content) / 1e6:.1f} MB"
            last = f"HTTP {r.status_code}"
        except Exception as ex:
            last = str(ex)[:120]
        time.sleep(3 * (k + 1))
    return False, last
