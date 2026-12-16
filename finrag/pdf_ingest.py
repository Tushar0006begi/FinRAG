"""Parse text-based bank statement PDFs into the same raw schema as a CSV.

Supports one-transaction-per-line layouts:  DATE  DESCRIPTION  AMOUNT  BALANCE
(optional Dr/Cr suffixes; wrapped description lines are appended to the previous row).
Debit vs credit is taken from a Dr/Cr marker when present, otherwise from the change in
running balance. Scanned/image PDFs need OCR first and are not supported."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_DATE = r"\d{2}[/-]\d{2}[/-]\d{4}|\d{4}-\d{2}-\d{2}|\d{2} [A-Za-z]{3} \d{4}"
_NUM = r"-?[\d,]+\.\d{2}"
LINE_RE = re.compile(rf"^(?P<date>{_DATE})\s+(?P<desc>.+?)\s+(?P<amt>{_NUM})\s*(?P<m1>Dr|Cr|DR|CR)?\s+"
                     rf"(?P<bal>{_NUM})\s*(?:Dr|Cr|DR|CR)?\s*$")
START_RE = re.compile(rf"^(?:{_DATE})\s")
CREDIT_WORDS = re.compile(r"SALARY|INTEREST|CREDIT|DEPOSIT|REFUND|RECEIVED|CASHBACK", re.I)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def pdf_lines(path: str | Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as e:                       # pragma: no cover
        raise ImportError("PDF support needs pypdf: pip install pypdf") from e
    lines: list[str] = []
    for page in PdfReader(str(path)).pages:
        lines += [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
    return lines


def parse_pdf_statement(path: str | Path) -> pd.DataFrame:
    """Return DataFrame[Date, Description, Debit, Credit, Balance]; raises ValueError if nothing parses."""
    # join wrapped lines: any non-dated line that follows a dated one is a description continuation
    merged: list[str] = []
    for line in pdf_lines(path):
        if START_RE.match(line):
            merged.append(line)
        elif merged and not LINE_RE.match(merged[-1]):
            merged[-1] += " " + line               # transaction line itself was wrapped
        elif merged and re.search(r"[A-Za-z]", line) and not re.search(r"(?i)page \d|opening balance|closing balance|statement", line):
            m = LINE_RE.match(merged[-1])
            merged[-1] = merged[-1].replace(m["desc"], m["desc"] + " " + line, 1)
    rows, prev_bal = [], None
    for line in merged:
        m = LINE_RE.match(line)
        if not m:
            continue
        amt, bal = abs(_num(m["amt"])), _num(m["bal"])
        marker = (m["m1"] or "").upper()
        if marker:
            is_credit = marker == "CR"
        elif prev_bal is not None:
            is_credit = bal > prev_bal
        else:
            is_credit = bool(CREDIT_WORDS.search(m["desc"]))
        rows.append({"Date": m["date"], "Description": m["desc"].strip(),
                     "Debit": "" if is_credit else amt, "Credit": amt if is_credit else "", "Balance": bal})
        prev_bal = bal
    if not rows:
        raise ValueError("No transactions found in this PDF. It may be scanned (needs OCR) or use an unsupported layout.")
    return pd.DataFrame(rows)
