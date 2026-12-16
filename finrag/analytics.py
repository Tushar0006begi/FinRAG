"""Deterministic spending analytics. Every number the assistant quotes comes from here,
never from an LLM, so figures are exact and testable."""
from __future__ import annotations

import pandas as pd

# Money moved to investments is treated as saving, not spending.
SAVINGS_CATEGORIES = {"Investments"}

# Annual limits (old regime, individual below 60). See data/policies/tax_deductions.md
SECTION_LIMITS = {"80C": 150_000, "80CCD(1B)": 50_000, "80D": 25_000}


def filter_txns(df: pd.DataFrame, month: str | None = None, category: str | None = None,
                merchant: str | None = None, direction: str | None = None) -> pd.DataFrame:
    """month may be 'YYYY-MM' or 'YYYY' (prefix match)."""
    out = df
    if month:
        out = out[out["month"].str.startswith(month)]
    if category:
        out = out[out["category"] == category]
    if merchant:
        out = out[out["merchant"].str.lower() == merchant.lower()]
    if direction:
        out = out[out["direction"] == direction]
    return out


def spending(df: pd.DataFrame) -> pd.DataFrame:
    """Debits that are real spending (investments excluded)."""
    return df[(df["direction"] == "debit") & ~df["category"].isin(SAVINGS_CATEGORIES)]


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    income = df[df["direction"] == "credit"].groupby("month")["credit"].sum()
    spend = spending(df).groupby("month")["debit"].sum()
    invested = df[(df["direction"] == "debit") & df["category"].isin(SAVINGS_CATEGORIES)].groupby("month")["debit"].sum()
    out = pd.DataFrame({"income": income, "spending": spend, "invested": invested}).fillna(0.0)
    out = out.reindex(sorted(df["month"].unique())).fillna(0.0)
    out["net_saved"] = out["income"] - out["spending"]
    out["savings_rate"] = (out["net_saved"] / out["income"]).where(out["income"] > 0)
    out.index.name = "month"
    return out


def savings_rate(df: pd.DataFrame, month: str | None = None) -> dict:
    d = filter_txns(df, month=month)
    income = float(d.loc[d["direction"] == "credit", "credit"].sum())
    spent = float(spending(d)["debit"].sum())
    invested = float(d.loc[(d["direction"] == "debit") & d["category"].isin(SAVINGS_CATEGORIES), "debit"].sum())
    return {"income": income, "spending": spent, "invested": invested, "net_saved": income - spent,
            "rate": (income - spent) / income if income > 0 else None}


def total_spend(df: pd.DataFrame, month=None, category=None, merchant=None) -> dict:
    """Total debits for the filter. With no category/merchant, investments are excluded."""
    d = filter_txns(df, month=month, category=category, merchant=merchant, direction="debit")
    if category is None and merchant is None:
        d = d[~d["category"].isin(SAVINGS_CATEGORIES)]
    return {"total": float(d["debit"].sum()), "count": int(len(d)), "txns": d}


def category_breakdown(df: pd.DataFrame, month: str | None = None) -> pd.DataFrame:
    d = spending(filter_txns(df, month=month))
    g = d.groupby("category")["debit"].agg(amount="sum", count="count").sort_values("amount", ascending=False)
    total = g["amount"].sum()
    g["share"] = g["amount"] / total if total else 0.0
    return g.reset_index()


def top_merchants(df: pd.DataFrame, n: int = 5, month=None, category=None) -> pd.DataFrame:
    d = spending(filter_txns(df, month=month, category=category))
    g = d.groupby("merchant")["debit"].agg(amount="sum", count="count").sort_values("amount", ascending=False)
    return g.head(n).reset_index()


def largest_transactions(df: pd.DataFrame, n: int = 5, month=None, category=None) -> pd.DataFrame:
    d = spending(filter_txns(df, month=month, category=category)).sort_values("debit", ascending=False)
    return d.head(n)[["date", "description", "merchant", "category", "debit"]].reset_index(drop=True)


def avg_monthly_spend(df: pd.DataFrame, category=None, merchant=None) -> dict:
    n_months = df["month"].nunique()
    t = total_spend(df, category=category, merchant=merchant)
    return {"average": t["total"] / n_months if n_months else 0.0, "months": n_months, "total": t["total"]}


def mom_change(df: pd.DataFrame, month_a: str, month_b: str, category=None, merchant=None) -> dict:
    """Compare month_b against month_a (b is the later month)."""
    a = total_spend(df, month=month_a, category=category, merchant=merchant)["total"]
    b = total_spend(df, month=month_b, category=category, merchant=merchant)["total"]
    return {"a": a, "b": b, "delta": b - a, "pct": (b - a) / a if a else None}


def monthly_trend(df: pd.DataFrame, category=None, merchant=None) -> pd.DataFrame:
    rows = []
    for m in sorted(df["month"].unique()):
        rows.append({"month": m, "spending": total_spend(df, month=m, category=category, merchant=merchant)["total"]})
    return pd.DataFrame(rows)


def detect_recurring(df: pd.DataFrame, min_months: int = 3, max_cv: float = 0.10,
                     max_per_month: float = 1.5) -> pd.DataFrame:
    """Merchants charged about once a month at a near-constant amount."""
    d = df[df["direction"] == "debit"]
    rows = []
    for merchant, g in d.groupby("merchant"):
        months = g["month"].nunique()
        if months < min_months or len(g) / months > max_per_month:
            continue
        mean = g["debit"].mean()
        cv = g["debit"].std(ddof=0) / mean if mean else 1.0
        if cv <= max_cv:
            rows.append({"merchant": merchant, "category": g["category"].mode().iat[0], "months": months,
                         "avg_amount": round(mean, 2), "last_date": g["date"].max().date().isoformat(),
                         "annualized": round(mean * 12, 2)})
    cols = ["merchant", "category", "months", "avg_amount", "last_date", "annualized"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("avg_amount", ascending=False).reset_index(drop=True)


def detect_anomalies(df: pd.DataFrame, iqr_k: float = 3.0, min_n: int = 4) -> pd.DataFrame:
    """Flag debits far above what is normal for that merchant (or category, for rare merchants).

    A transaction is flagged when amount > Q3 + k*IQR of its reference group. The reference
    group is the same merchant if it has >= min_n debits, otherwise the whole category."""
    d = df[df["direction"] == "debit"]
    merchant_counts = d["merchant"].value_counts()
    rows = []
    for idx, t in d.iterrows():
        if merchant_counts[t["merchant"]] >= min_n:
            ref, scope = d[d["merchant"] == t["merchant"]], "merchant"
        else:
            ref, scope = d[d["category"] == t["category"]], "category"
        if len(ref) < min_n:
            continue
        q1, q3 = ref["debit"].quantile([0.25, 0.75])
        threshold = q3 + iqr_k * (q3 - q1)
        if t["debit"] > threshold:
            rows.append({"date": t["date"], "merchant": t["merchant"], "category": t["category"],
                         "amount": t["debit"], "typical": float(ref["debit"].median()),
                         "compared_with": scope})
    cols = ["date", "merchant", "category", "amount", "typical", "compared_with"]
    return pd.DataFrame(rows, columns=cols).sort_values("amount", ascending=False).reset_index(drop=True)


def tax_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Tax-saving outflows found in the statement vs. statutory limits (old regime)."""
    d = df[df["tax_section"].notna()]
    rows = []
    for section, limit in SECTION_LIMITS.items():
        g = d[d["tax_section"] == section]
        used = float(g["debit"].sum())
        rows.append({"section": section, "claimed_from_statement": used, "limit": float(limit),
                     "remaining": max(float(limit) - used, 0.0),
                     "over_limit": max(used - float(limit), 0.0),
                     "sources": ", ".join(sorted(g["merchant"].unique()))})
    return pd.DataFrame(rows)
