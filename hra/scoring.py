"""HR analytics adoption score (0-3) from annual-report text.

Each report gets the HIGHEST level that the company itself describes:
    0 = no disclosure
    1 = HR technology (HRMS/HCM platform, named HR vendor, AI-based recruitment, digital HR)
    2 = an HR / people analytics tool, team, dashboard or roadmap
    3 = predictive or advanced people analytics

Matches are found with the regular expressions in LEVELS. A match is *flagged* and not
scored when it sits next to training vocabulary (a course topic) or inside a related-party
table (a vendor owned by a director). Level-3 matches only count when HR words are close by,
so that predictive analytics for plants or customers is ignored.
"""
import re
import shutil
import subprocess

from .config import BRSR_FIRST_FY, fy_end

LEVELS = {
    3: {  # predictive / advanced people analytics
        "predictive_analytics": r"predictive\s+(?:and\s+\w+\s+)?(?:people\s+|hr\s+|workforce\s+|talent\s+)?(?:analytics|model\w*|attrition|turnover|retention)",
        "attrition_prediction": r"attrition\s+(?:prediction|predictive)",
        "ml_hr": r"machine\s+learning.{0,60}(?:attrition|retention|hiring|talent)",
    },
    2: {  # HR / people analytics specifically
        "people_analytics": r"people[\s-]+analytics",
        "hr_analytics": r"\bhr[\s-]+analytics",
        "workforce_analytics": r"workforce[\s-]+analytics",
        "talent_analytics": r"talent[\s-]+analytics",
        "human_capital_analytics": r"human[\s-]+capital[\s-]+analytics",
        "employee_analytics": r"employee[\s-]+analytics",
        "attrition_analytics": r"attrition[\s-]+(?:analytics|analysis|model\w*)",
        "hr_dashboard": r"(?:hr|people|workforce|talent)[\s-]+dashboards?",
        "hr_data_team": r"(?:hr|people|workforce)\s+(?:metrics|data)\s+(?:team|platform|warehouse|lake)",
        "engagement_analytics": r"(?:engagement|sentiment)\s+analytics|employee\s+sentiment\s+analysis",
        "people_insights": r"(?:people|workforce|talent)\s+insights",
        "cost_analytics": r"(?:talent\s+acquisition\s+cost|workforce\s+planning|diversity)\s+analytics",
    },
    1: {  # HR technology / AI in HR
        "hr_platform": r"\b(?:hrms|hris)\b|\bhcm\s+(?:platform|system|suite|cloud)|successfactors|sap\s+success\s+factors|darwinbox|zinghr|\bkeka\b|peoplesoft|greythr|workday\s+(?:hcm|platform|system|software|cloud)|oracle\s+(?:fusion\s+)?hcm|sap\s+(?:hr|hcm)",
        "ai_hr": r"(?:\bai\b|artificial\s+intelligence)[\s-]*(?:driven|based|enabled|powered|led)?\s*(?:digital\s+)?(?:talent\s+(?:assessment|acquisition)|recruit\w*|hiring|interview\w*|\bhr\b)",
        "digital_hr": r"hr\s+digital\s+transformation|hr\s*tech(?:nology)?\b|digiti[sz]\w*\s+(?:of\s+)?(?:core\s+)?hr\b|digital\s+hr\b",
        "data_driven_hr": r"data[\s-]+driven\s+(?:hr|people|talent|workforce)",
        "hr_chatbot": r"(?:hr|employee)[\s-]+chat\s*bots?",
    },
}
PATTERNS = {lvl: {k: re.compile(v, re.I) for k, v in d.items()} for lvl, d in LEVELS.items()}

# A mention is flagged (not scored) if one of these appears within CTX characters of it.
TRAINING_CONTEXT = re.compile(r"training|programme|programs\b|program\b|course|workshop|competenc|curriculum|upskill|webinar", re.I)
RELATED_PARTY = re.compile(r"related\s+part(?:y|ies)|entit(?:y|ies)\s+where\s+(?:a\s+)?directors?|where\s+directors?\s+(?:is|are)\s+interested", re.I)
# Level-3 matches count only with HR words within 100 characters.
HR_CONTEXT = re.compile(r"\b(?:hr|people|workforce|talent|attrition|recruit\w*|hiring|human\s+capital)\b", re.I)

MERGE_GAP = 150     # matches closer than this many characters form one mention
CTX = 70            # characters either side checked for training / related-party words
SNIPPET = 150       # characters either side saved with each mention
MAX_SNIPPETS = 15   # mentions saved per report

# BRSR tables: candidate text windows for employee turnover and headcount.
RX_TURNOVER_RATE = re.compile(r"turnover\s+rate", re.I)
RX_PERM = re.compile(r"permanent\s+employees", re.I)
RX_TOTAL_EMP = re.compile(r"total\s+employees\s*\(\s*d\s*\+\s*e\s*\)", re.I)


def norm(text):
    return re.sub(r"\s+", " ", text)


def find_spans(text):
    spans = []
    for lvl, d in PATTERNS.items():
        for key, rx in d.items():
            for m in rx.finditer(text):
                if lvl == 3 and not HR_CONTEXT.search(text[max(0, m.start() - 100): m.end() + 100]):
                    continue
                spans.append((m.start(), m.end(), lvl, key))
    return spans


def merge_spans(spans):
    merged = []
    for s, e, lvl, key in sorted(spans):
        if merged and s <= merged[-1]["end"] + MERGE_GAP:
            m = merged[-1]
            m["end"] = max(m["end"], e)
            m["level"] = max(m["level"], lvl)
            m["terms"].add(key)
        else:
            merged.append(dict(start=s, end=e, level=lvl, terms={key}))
    return merged


def mentions_in_text(text):
    """All mentions in a (whitespace-normalised) text, each with level, flag and snippet."""
    out = []
    for m in merge_spans(find_spans(text)):
        ctx = text[max(0, m["start"] - CTX): m["end"] + CTX]
        if TRAINING_CONTEXT.search(ctx):
            reason = "training"
        elif RELATED_PARTY.search(ctx):
            reason = "related_party"
        else:
            reason = ""
        m["flag"], m["reason"] = bool(reason), reason
        m["text"] = text[max(0, m["start"] - SNIPPET): m["end"] + SNIPPET]
        out.append(m)
    return out


def score_text(text):
    """Score for a single piece of text ('flagged' if every mention is flagged)."""
    ms = mentions_in_text(norm(text))
    if ms and all(m["flag"] for m in ms):
        return "flagged"
    return max([m["level"] for m in ms if not m["flag"]], default=0)


# ---------------------------------------------------------------------------------------
# PDFs
# ---------------------------------------------------------------------------------------
def read_pages(path):
    """Page texts with PyMuPDF; falls back to poppler's pdftotext if that fails."""
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    pages = []
    try:
        doc = fitz.open(path)
        pages = [doc[p].get_text() for p in range(len(doc))]
        doc.close()
    except Exception:
        pages = []
    if pages:
        return pages
    exe = shutil.which("pdftotext")
    if exe:
        res = subprocess.run([exe, str(path), "-"], capture_output=True, timeout=300)
        parts = res.stdout.decode("utf-8", "ignore").split("\f")
        if parts and not parts[-1].strip():
            parts = parts[:-1]
        if parts:
            return parts
    raise ValueError("PDF unreadable (PyMuPDF and pdftotext both failed)")


def score_pdf(path, symbol, fy):
    """Score one annual report page by page and collect BRSR candidate windows.

    Returns (report_row, mention_rows, brsr_rows).
    """
    pages = read_pages(path)
    words, found, brsr = 0, [], []
    for pno, page_text in enumerate(pages):
        text = norm(page_text)
        words += len(text.split())
        for m in mentions_in_text(text):
            m["page"] = pno + 1
            found.append(m)
        if fy >= BRSR_FIRST_FY:
            n_turn = sum(b["kind"] == "turnover" for b in brsr)
            if RX_TURNOVER_RATE.search(text) and RX_PERM.search(text) and n_turn < 3:
                m = RX_PERM.search(text)
                w = text[m.start(): m.start() + 500]
                brsr.append(dict(symbol=symbol, fy=fy, kind="turnover", page=pno + 1, window=w,
                                 numbers=" | ".join(re.findall(r"\d{1,3}(?:\.\d+)?\s?%?", w)[:12])))
            m = RX_TOTAL_EMP.search(text)
            if m and sum(b["kind"] == "employees" for b in brsr) < 3:
                w = text[m.start(): m.start() + 250]
                brsr.append(dict(symbol=symbol, fy=fy, kind="employees", page=pno + 1, window=w,
                                 numbers=" | ".join(re.findall(r"\d[\d,]*", w[len(m.group(0)):])[:6])))
    scored = [m for m in found if not m["flag"]]
    row = dict(symbol=symbol, fy=fy, fy_end=fy_end(fy), pages=len(pages), words=words,
               n_mentions=len(scored), n_flagged=len(found) - len(scored),
               hra_score=max([m["level"] for m in scored], default=0))
    snips = [dict(symbol=symbol, fy=fy, page=m["page"], level=m["level"], terms="+".join(sorted(m["terms"])),
                  flagged=int(m["flag"]), flag_reason=m["reason"], text=m["text"])
             for m in found[:MAX_SNIPPETS]]
    return row, snips, brsr


# Sentences with known answers; run `python scripts/01_collect_and_score_reports.py --self-test`.
SELF_TESTS = [
    ("Through descriptive and predictive people analytics we empower decisions.", 3),
    ("A centralized HR analytics team has been set up to track key HR metrics.", 2),
    ("Our interventions to improve functional competency include BizUp, HR Analytics, Business Analytics.", "flagged"),
    ("An AI-powered digital recruitment platform was launched.", 1),
    ("Implementation of predictive analytics and early warning systems improves asset reliability.", 0),
    ("Darwinbox Digital Solutions Private Limited Entity where a Director is interested Professional charges", "flagged"),
]


def self_test(verbose=True):
    ok = True
    for text, expected in SELF_TESTS:
        got = score_text(text)
        ok &= got == expected
        if verbose:
            print("OK   " if got == expected else "FAIL ", got, "|", text)
    return ok
