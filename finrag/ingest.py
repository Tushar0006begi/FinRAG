"""Load, clean and categorise a bank statement."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

COLUMN_ALIASES = {
    "date": ["date", "txn date", "transaction date", "value date", "posting date"],
    "description": ["description", "narration", "particulars", "details", "remarks", "transaction remarks"],
    "debit": ["debit", "withdrawal", "withdrawals", "withdrawal amt.", "withdrawal amt", "dr", "debit amount"],
    "credit": ["credit", "deposit", "deposits", "deposit amt.", "deposit amt", "cr", "credit amount"],
    "balance": ["balance", "closing balance", "running balance"],
}

# (category, merchant, regex, direction)  direction: 'c' credit, 'd' debit, 'b' both. First match wins.
RULES: list[tuple[str, str, str, str]] = [
    ("Salary", "Acme Tech", r"SALARY|ACME", "c"),
    ("Interest", "Bank Interest", r"INTEREST", "c"),
    ("Rent", "Landlord", r"\bRENT\b", "d"),
    ("Investments", "Axis ELSS", r"\bELSS\b", "d"),
    ("Investments", "HDFC Mutual Fund", r"MUTUAL FUND|\bSIP\b", "d"),
    ("Investments", "PPF", r"\bPPF\b", "d"),
    ("Investments", "NPS", r"\bNPS\b", "d"),
    ("Insurance", "Star Health", r"STAR HEALTH", "d"),
    ("Insurance", "LIC", r"\bLIC\b", "d"),
    ("Insurance", "Insurance", r"INSURANCE|PREMIUM", "d"),
    ("Subscriptions", "Netflix", r"NETFLIX", "d"),
    ("Subscriptions", "Spotify", r"SPOTIFY", "d"),
    ("Subscriptions", "Cult Fit", r"\bCULT\b", "d"),
    ("Food & Dining", "Swiggy", r"SWIGGY", "d"),
    ("Food & Dining", "Zomato", r"ZOMATO", "d"),
    ("Groceries", "BigBasket", r"BIGBASKET", "d"),
    ("Groceries", "DMart", r"\bDMART\b", "d"),
    ("Groceries", "Blinkit", r"BLINKIT", "d"),
    ("Transport", "Uber", r"\bUBER\b", "d"),
    ("Transport", "Ola", r"\bOLA\b", "d"),
    ("Transport", "Petrol Pump", r"PETROL|\bFUEL\b", "d"),
    ("Shopping", "Amazon", r"AMAZON", "d"),
    ("Shopping", "Myntra", r"MYNTRA", "d"),
    ("Shopping", "Croma", r"CROMA", "d"),
    ("Shopping", "Flipkart", r"FLIPKART", "d"),
    ("Utilities", "Jio", r"\bJIO\b", "d"),
    ("Utilities", "Airtel", r"AIRTEL", "d"),
    ("Utilities", "MSEB Electricity", r"ELECTRICITY|\bMSEB\b", "d"),
    ("Health", "Apollo Pharmacy", r"APOLLO|PHARMACY", "d"),
    ("Entertainment", "BookMyShow", r"BOOKMYSHOW", "d"),
    ("Cash", "ATM Cash", r"\bATM\b", "d"),
]
_COMPILED = [(c, m, re.compile(p), d) for c, m, p, d in RULES]

# Which transactions count towards Indian tax-saving sections (old regime).
TAX_RULES = [
    ("80C", re.compile(r"\bELSS\b|\bPPF\b|\bLIC\b")),
    ("80CCD(1B)", re.compile(r"\bNPS\b")),
    ("80D", re.compile(r"STAR HEALTH|HEALTH INSURANCE")),
]


def categorize(description: str, is_credit: bool) -> tuple[str, str]:
    """Return (category, merchant) for one transaction description."""
    desc = str(description).upper()
    for cat, merchant, rx, direction in _COMPILED:
        if direction == "c" and not is_credit:
            continue
        if direction == "d" and is_credit:
            continue
        if rx.search(desc):
            return cat, merchant
    words = re.sub(r"[^A-Za-z ]", " ", str(description)).split()
    merchant = " ".join(words[:3]).title() or "Unknown"
    return ("Transfers In" if is_credit else "Other"), merchant


def _tax_section(description: str, is_credit: bool):
    if is_credit:
        return None
    desc = str(description).upper()
    for section, rx in TAX_RULES:
        if rx.search(desc):
            return section
    return None


def _to_number(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.replace(r"[₹,\s]", "", regex=True).replace({"nan": "", "None": ""})
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed[missing] = pd.to_datetime(s[missing], dayfirst=True, errors="coerce", format="mixed")
    return parsed


def load_statement(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load a statement CSV, text-based PDF (or DataFrame) into the canonical schema.

    Output columns: txn_id, date, description, debit, credit, balance, amount,
    direction, category, merchant, tax_section, month.
    """
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    elif str(source).lower().endswith(".pdf"):
        from .pdf_ingest import parse_pdf_statement
        raw = parse_pdf_statement(source)
    else:
        raw = pd.read_csv(source)
    lookup = {c.strip().lower(): c for c in raw.columns}
    rename = {}
    for canon, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in lookup:
                rename[lookup[a]] = canon
                break
    raw = raw.rename(columns=rename)
    missing = [c for c in ("date", "description", "debit", "credit") if c not in raw.columns]
    if missing:
        raise ValueError(f"Statement is missing required column(s): {missing}. Found: {list(raw.columns)}")

    df = pd.DataFrame({
        "date": _parse_dates(raw["date"]),
        "description": raw["description"].astype(str).str.strip(),
        "debit": _to_number(raw["debit"]),
        "credit": _to_number(raw["credit"]),
        "balance": _to_number(raw["balance"]) if "balance" in raw.columns else float("nan"),
    })
    n_before = len(df)
    df = df[df["date"].notna() & ((df["debit"] > 0) | (df["credit"] > 0))].copy()
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["amount"] = df["credit"] - df["debit"]
    df["direction"] = ["credit" if c > 0 else "debit" for c in df["credit"]]
    cats = [categorize(d, c) for d, c in zip(df["description"], df["direction"] == "credit")]
    df["category"] = [c for c, _ in cats]
    df["merchant"] = [m for _, m in cats]
    df["tax_section"] = [_tax_section(d, c) for d, c in zip(df["description"], df["direction"] == "credit")]
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df.insert(0, "txn_id", [f"t{i:04d}" for i in range(len(df))])
    df.attrs["dropped_rows"] = n_before - len(df)
    return df
