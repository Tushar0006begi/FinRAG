"""End-to-end question answering: route -> (analytics tools and/or retrieval) -> answer."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import analytics as A
from .tax import compare_regimes
from .chunking import build_summary_chunks, build_transaction_chunks, load_policy_chunks
from .retriever import HybridRetriever
from .router import POLICY_RE, Parsed, parse_question
from .utils import fmt_inr, month_label

DEFAULT_POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
MIN_COSINE = 0.15      # below this, the best policy passage is considered unrelated -> abstain
ABSTAIN_MSG = ("I couldn't find that in the policy documents or your statement, so I won't guess. "
               "Try asking about your spending, or about tax deductions, tax regimes, or health/term insurance terms.")


@dataclass
class Answer:
    question: str
    text: str
    route: str
    intent: str
    table: pd.DataFrame | None = None
    sources: list[dict] = field(default_factory=list)
    used_llm: bool = False
    abstained: bool = False
    parsed: Parsed | None = None


def _period(p: Parsed, df: pd.DataFrame) -> str:
    if p.months:
        return "in " + month_label(p.months[0])
    months = sorted(df["month"].unique())
    return f"between {month_label(months[0])} and {month_label(months[-1])}"


def _subject(p: Parsed) -> str:
    return p.merchant or (p.category and f"{p.category}") or "all spending (excluding investments)"


class FinanceQA:
    def __init__(self, df: pd.DataFrame, policy_dir: str | Path = DEFAULT_POLICY_DIR, llm=None,
                 retriever: HybridRetriever | None = None):
        self.df, self.llm = df, llm
        self.chunks = load_policy_chunks(policy_dir) + build_summary_chunks(df) + build_transaction_chunks(df)
        self.retriever = retriever or HybridRetriever(self.chunks)

    # ---------------------------------------------------------------- analytics tools
    def _run_analytics(self, p: Parsed) -> tuple[str, pd.DataFrame | None, list[dict]]:
        df, m = self.df, (p.months[0] if p.months else None)
        src = [{"id": "analytics", "label": f"statement analytics ({p.intent})", "kind": "analytics"}]
        i = p.intent

        if i == "spend_total":
            r = A.total_spend(df, month=m, category=p.category, merchant=p.merchant)
            if r["count"] == 0:
                return f"I found no matching transactions for {_subject(p)} {_period(p, df)}.", None, src
            top = r["txns"].sort_values("debit", ascending=False).head(5)[["date", "description", "debit"]]
            return (f"You spent {fmt_inr(r['total'])} on {_subject(p)} {_period(p, df)} across "
                    f"{r['count']} transactions."), top.reset_index(drop=True), src
        if i == "category_breakdown":
            t = A.category_breakdown(df, month=m)
            lines = ", ".join(f"{r.category} {fmt_inr(r.amount)} ({r.share:.0%})" for r in t.head(5).itertuples())
            return f"Spending by category {_period(p, df)}: {lines}.", t, src
        if i == "top_merchants":
            t = A.top_merchants(df, n=p.n, month=m, category=p.category)
            lines = ", ".join(f"{r.merchant} {fmt_inr(r.amount)}" for r in t.itertuples())
            return f"Top {len(t)} merchants by spend {_period(p, df)}: {lines}.", t, src
        if i == "largest_txn":
            t = A.largest_transactions(df, n=p.n, month=m, category=p.category)
            if t.empty:
                return "No matching transactions found.", None, src
            r0 = t.iloc[0]
            return (f"Your largest expense {_period(p, df)} was {fmt_inr(r0.debit)} to {r0.merchant} "
                    f"on {r0.date:%d %b %Y} ({r0.description})."), t, src
        if i == "recurring":
            t = A.detect_recurring(df)
            if t.empty:
                return "I didn't find any payments that repeat monthly at a steady amount.", None, src
            per_month = t.loc[t["category"] != "Investments", "avg_amount"].sum()
            names = ", ".join(f"{r.merchant} ({fmt_inr(r.avg_amount)})" for r in t.itertuples())
            return (f"I found {len(t)} recurring monthly payments: {names}. Excluding investments they cost about "
                    f"{fmt_inr(per_month)} per month."), t, src
        if i == "anomalies":
            t = A.detect_anomalies(df)
            if t.empty:
                return "I found no unusually large transactions.", None, src
            lines = "; ".join(f"{fmt_inr(r.amount)} to {r.merchant} on {r.date:%d %b %Y} "
                              f"(typical for {r.category}: {fmt_inr(r.typical)})" for r in t.itertuples())
            return f"{len(t)} unusual transaction(s): {lines}.", t, src
        if i == "savings_rate":
            r = A.savings_rate(df, month=m)
            if r["rate"] is None:
                return "No income found for that period, so a savings rate can't be computed.", None, src
            return (f"Your savings rate {_period(p, df)} was {r['rate']:.1%}: income {fmt_inr(r['income'])}, "
                    f"spending {fmt_inr(r['spending'])}, leaving {fmt_inr(r['net_saved'])} "
                    f"(of which {fmt_inr(r['invested'])} went into investments, counted as saved)."), None, src
        if i == "income":
            r = A.savings_rate(df, month=m)
            return f"Your income {_period(p, df)} was {fmt_inr(r['income'])}.", None, src
        if i == "avg_monthly":
            r = A.avg_monthly_spend(df, category=p.category, merchant=p.merchant)
            return (f"You spent {fmt_inr(r['average'])} per month on {_subject(p)} on average over "
                    f"{r['months']} months (total {fmt_inr(r['total'])})."), None, src
        if i == "mom_change":
            months = sorted(df["month"].unique())
            if len(p.months) >= 2:
                a, b = sorted(p.months[:2])
            elif len(p.months) == 1 and p.months[0] in months and months.index(p.months[0]) > 0:
                b = p.months[0]; a = months[months.index(b) - 1]
            else:
                a, b = months[-2], months[-1]
            r = A.mom_change(df, a, b, category=p.category, merchant=p.merchant)
            if r["pct"] is None:
                return f"{_subject(p)} spend was {fmt_inr(r['b'])} in {month_label(b)} and nothing in {month_label(a)}.", None, src
            direction = "up" if r["delta"] > 0 else "down" if r["delta"] < 0 else "unchanged"
            return (f"{_subject(p)} spend was {fmt_inr(r['b'])} in {month_label(b)} vs {fmt_inr(r['a'])} in "
                    f"{month_label(a)}: {direction} {fmt_inr(abs(r['delta']))} ({abs(r['pct']):.0%})."), None, src
        if i == "monthly_trend":
            t = A.monthly_trend(df, category=p.category, merchant=p.merchant)
            hi, lo = t.loc[t["spending"].idxmax()], t.loc[t["spending"].idxmin()]
            return (f"Monthly spend on {_subject(p)}: highest in {month_label(hi.month)} ({fmt_inr(hi.spending)}), "
                    f"lowest in {month_label(lo.month)} ({fmt_inr(lo.spending)})."), t, src
        if i == "tax_summary":
            t = A.tax_summary(df)
            lines = []
            for r in t.itertuples():
                if r.claimed_from_statement or r.section == "80C":
                    lines.append(f"{r.section}: {fmt_inr(r.claimed_from_statement)} of {fmt_inr(r.limit)} used "
                                 f"({fmt_inr(r.remaining)} room left; from {r.sources or 'none'})")
            return ("Tax-saving payments found in your statement: " + "; ".join(lines) +
                    ". Limits are for the old regime and the 80D limit assumes self/family under 60."), t, src
        if i == "regime_compare":
            sal = df[df["category"] == "Salary"]["credit"].sum()
            if sal <= 0:
                return "I couldn't find salary credits in the statement to estimate your tax.", None, src
            months = df["month"].nunique()
            gross = float(sal) * 12 / months
            ts = A.tax_summary(df).set_index("section")["claimed_from_statement"]
            ts = ts * 12 / months
            c = compare_regimes(gross, ts["80C"], ts["80CCD(1B)"], ts["80D"])
            t = pd.DataFrame([
                {"regime": "new", "taxable_income": c.new["taxable"], "tax_incl_cess": c.new["tax"]},
                {"regime": "old", "taxable_income": c.old["taxable"], "tax_incl_cess": c.old["tax"]}])
            return (f"Treating your salary credits as annual gross income of {fmt_inr(gross)} (if these are "
                    f"take-home amounts your real gross is higher) and your statement's 80C/80CCD(1B)/80D payments "
                    f"as deductions, estimated tax is {fmt_inr(c.new['tax'])} under the new regime vs "
                    f"{fmt_inr(c.old['tax'])} under the old regime, so the {c.better} regime is cheaper by "
                    f"{fmt_inr(c.saving)}. Estimate only: no surcharge, HRA or home-loan deductions."), t, src
        if i == "lookup":
            if p.merchant or p.category or p.months:
                d = A.filter_txns(df, month=m, category=p.category, merchant=p.merchant)
                t = d.sort_values("date", ascending=False).head(10)[["date", "description", "debit", "credit"]]
                return f"Showing {len(t)} of {len(d)} matching transactions (most recent first).", t.reset_index(drop=True), src
            hits = self.retriever.search(p.question, k=5, kinds={"txn"})
            if not hits:
                return "No transactions matched that search.", None, src
            t = pd.DataFrame([{"id": h.chunk.id, "transaction": h.chunk.text, "score": round(h.score, 4)} for h in hits])
            src = [{"id": h.chunk.id, "label": h.chunk.text, "kind": "txn"} for h in hits]
            return f"Closest {len(hits)} transaction(s) to your search.", t, src
        return "", None, src

    # ---------------------------------------------------------------- policy retrieval
    def _policy(self, p: Parsed):
        query = p.question
        if p.route == "hybrid":
            # the personal part ("how much have I...") would pollute retrieval; search on the rule terms only
            terms = [m.group(0) for m in POLICY_RE.finditer(p.question)]
            query = ("section " if p.intent == "tax_summary" else "") + " ".join(terms)
        hits = self.retriever.search(query, k=3, kinds={"policy"})
        if not hits or hits[0].cosine < MIN_COSINE:
            return [], []
        return hits, [{"id": h.chunk.id, "label": h.chunk.label, "kind": "policy", "score": round(h.score, 4)} for h in hits]

    # ---------------------------------------------------------------- public API
    def answer(self, question: str) -> Answer:
        p = parse_question(question, self.df)
        facts, table, sources, hits = "", None, [], []
        if p.route in ("analytics", "hybrid"):
            facts, table, sources = self._run_analytics(p)
        if p.route in ("policy", "hybrid"):
            hits, psrc = self._policy(p)
            sources += psrc

        if not facts and not hits:
            return Answer(question, ABSTAIN_MSG, p.route, p.intent, abstained=True, parsed=p)

        contexts = [(h.chunk.label, h.chunk.meta["body"]) for h in hits]
        text, used_llm = None, False
        if self.llm is not None:
            try:
                text, used_llm = self.llm.generate(question, facts, contexts), True
            except Exception:
                text = None
        if not text:
            parts = [facts] if facts else []
            if hits:
                top = hits[0].chunk
                parts.append(f"{top.meta['body']} [{top.label}]")
                if len(hits) > 1:
                    parts.append("Related: " + "; ".join(h.chunk.label for h in hits[1:]))
            text = "\n\n".join(parts)
        return Answer(question, text, p.route, p.intent, table, sources, used_llm, False, p)
