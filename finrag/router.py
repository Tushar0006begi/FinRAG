"""Rule-based question understanding: route (analytics / policy / hybrid), intent and entities.

Rules are deliberately transparent and unit-tested; an LLM classifier could replace them
behind the same `parse_question` signature."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .utils import MONTH_NAMES

POLICY_RE = re.compile(
    r"\b(waiting period|co-?pay(?:ment)?|deductibles?|exclusions?|moratorium|free[- ]look|claims?|cashless|"
    r"reimbursement|sum assured|riders?|deductions?|80c|80d|80ccd\S*|regimes?|slabs?|rebate|87a|"
    r"standard deduction|hra|lock-?in|emergency fund|pre-?existing|no[- ]claim|room rent|sub-?limits?|"
    r"settlement ratio|ppf|elss|nps|section|term (?:plan|insurance|cover)|50/30/20|endowment|"
    r"coverage|portability|tax)\b", re.I)
PERSONAL_RE = re.compile(
    r"\b(did i|have i|i['’]?ve|i (?:spent|paid|invested|earned|saved)|my (?:spending|spend|expenses|statement|"
    r"transactions|investments?|income|savings|payments?|subscriptions?)|so far|room (?:is )?(?:left|remaining)|"
    r"how much (?:did|have|do) i|am i|are my|was my|were my|for me)\b", re.I)
ANALYTIC_RE = re.compile(
    r"\b(spent|spend|spending|paid|pay|invested|income|earn|earned|salary|saving|savings|saved|how much|total|"
    r"top|biggest|largest|average|avg|subscriptions?|recurring|unusual|anomal\w*|spike|compare|trend|breakdown|"
    r"where does|transactions?|expenses?|expensive|cost|bills?|purchase|payment|monthly|per month|show|list|"
    r"find|autopay|most)\b", re.I)

CATEGORY_HINTS = [
    ("Food & Dining", r"food|dining|restaurant|eating out|eat out|takeaway|takeout"),
    ("Groceries", r"grocer"),
    ("Transport", r"transport|commute|\bcab|taxi|\brides?\b|petrol|fuel"),
    ("Shopping", r"shopping|online shop"),
    ("Rent", r"\brent\b"),
    ("Utilities", r"utilit|electric|recharge|mobile bill|phone bill"),
    ("Subscriptions", r"subscription"),
    ("Insurance", r"insurance|premium"),
    ("Health", r"pharmacy|medical|medicine|doctor|\bhealth\b(?!\s+insurance)"),
    ("Investments", r"invest|\bsip\b|mutual fund"),
    ("Entertainment", r"entertainment|movie"),
    ("Cash", r"\bcash\b|\batm\b"),
]
MONTH_RE = re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
                      r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b(?:[ ,]+(20\d\d))?", re.I)


@dataclass
class Parsed:
    question: str
    route: str                      # 'analytics' | 'policy' | 'hybrid'
    intent: str                     # see INTENTS in qa.py
    months: list[str] = field(default_factory=list)   # 'YYYY-MM'
    category: str | None = None
    merchant: str | None = None
    n: int = 5


def resolve_months(q: str, df: pd.DataFrame) -> list[str]:
    available = sorted(df["month"].unique())
    found: list[str] = []
    for m in MONTH_RE.finditer(q):
        word, year = m.group(1).lower(), m.group(2)
        if word == "may" and not re.search(r"\b(in|of|for|during|than|to|since|from|and|vs|versus|with)\s+may\b|"
                                           r"\bmay\s+20\d\d", q, re.I):
            continue                 # 'may' as a verb
        num = MONTH_NAMES[word]
        if year:
            found.append(f"{year}-{num:02d}")
        else:
            cands = [a for a in available if int(a[5:]) == num]
            if cands:
                found.append(cands[-1])
    if not found and re.search(r"\blast month\b", q, re.I) and available:
        found.append(available[-1])
    return found


def detect_category(q: str) -> str | None:
    for cat, pat in CATEGORY_HINTS:
        if re.search(pat, q, re.I):
            return cat
    return None


def detect_merchant(q: str, df: pd.DataFrame) -> str | None:
    for m in sorted(df["merchant"].unique(), key=len, reverse=True):
        if len(m) >= 3 and re.search(r"\b" + re.escape(m.lower()) + r"\b", q.lower()):
            return m
    return None


def detect_intent(q: str, p: Parsed) -> str:
    ql = q.lower()
    has = lambda pat: re.search(pat, ql) is not None
    if has(r"regime"):
        return "regime_compare"
    if has(r"80c|80d|80ccd|tax sav|deduction"):
        return "tax_summary"
    if has(r"subscription|recurring|autopay|auto-debit|standing instruction") and not has(r"spend on|spent on"):
        return "recurring"
    if has(r"unusual|anomal|spike|outlier|suspicious|abnormal|unexpected"):
        return "anomalies"
    if has(r"savings rate|saving rate|how much .*\bsav|\bsaved\b|am i saving"):
        return "savings_rate"
    if has(r"average|\bavg\b|on average"):
        return "avg_monthly"
    if has(r"compar|versus|\bvs\b|change|increase|decrease|more than|less than|went up|went down"):
        return "mom_change"
    if has(r"trend|each month|per month|month by month|month-by-month|over time|monthly spend"):
        return "monthly_trend"
    if has(r"breakdown|where does my money|by category|categories|distribution|split"):
        return "category_breakdown"
    if has(r"single|biggest expense|largest expense|biggest purchase|largest purchase|largest transaction|"
           r"biggest transaction|most expensive"):
        return "largest_txn"
    if has(r"\btop\b|\bmost\b|biggest|largest") and not p.merchant:
        return "top_merchants"
    if has(r"\b(income|earn|earned|salary|credited)\b") and not has(r"spen"):
        return "income"
    entity = bool(p.merchant or p.category or p.months)
    if has(r"\b(show|find|list|search)\b") and (has(r"transaction|payment|purchase|charge|debit|credit|entries") or not entity):
        return "lookup"
    return "spend_total"


def parse_question(q: str, df: pd.DataFrame) -> Parsed:
    has_policy = bool(POLICY_RE.search(q))
    has_personal = bool(PERSONAL_RE.search(q))
    p = Parsed(question=q, route="policy", intent="policy")
    p.months = resolve_months(q, df)
    p.merchant = detect_merchant(q, df)
    p.category = None if p.merchant else detect_category(q)
    top = re.search(r"\btop (\d+)\b", q, re.I)
    p.n = int(top.group(1)) if top else 5

    entity = bool(p.merchant or p.category or p.months)
    if has_policy and has_personal:
        p.route = "hybrid"
    elif has_policy:
        p.route = "policy"
    elif ANALYTIC_RE.search(q) or entity:
        p.route = "analytics"
    else:
        p.route = "policy"          # nothing analytic: search the docs (will abstain if no match)
    if p.route in ("analytics", "hybrid"):
        p.intent = detect_intent(q, p)
    return p
