"""Evaluation harness.

1. Retrieval: hit@1 / hit@3 / MRR on a labelled policy question set, for BM25, vector and hybrid.
2. Abstention: out-of-scope questions must NOT return a policy answer.
3. Analytics: end-to-end questions whose expected numbers are computed independently
   (from the generator's TRUE categories, not from finrag's own code paths).

Run:  python -m finrag.evaluate [--write]   (--write saves eval/results.md)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from . import sample_data
from .chunking import load_policy_chunks
from .ingest import load_statement
from .qa import DEFAULT_POLICY_DIR, FinanceQA
from .retriever import HybridRetriever
from .utils import fmt_inr

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"


def retrieval_metrics(mode: str, chunks=None, cases=None, expand: bool = True) -> dict:
    chunks = chunks or load_policy_chunks(DEFAULT_POLICY_DIR)
    cases = cases or json.loads((EVAL_DIR / "policy_eval.json").read_text())
    r = HybridRetriever(chunks, mode=mode, expand=expand)
    ranks, misses = [], []
    for c in cases:
        hits = r.search(c["question"], k=5, kinds={"policy"})
        rank = next((h.rank for h in hits if h.chunk.source == c["doc"] and h.chunk.heading == c["heading"]), None)
        ranks.append(rank)
        if rank is None or rank > 3:
            misses.append((c["question"], rank, hits[0].chunk.label if hits else None))
    n = len(cases)
    return {"mode": mode, "n": n,
            "hit@1": sum(r_ == 1 for r_ in ranks) / n,
            "hit@3": sum(r_ is not None and r_ <= 3 for r_ in ranks) / n,
            "mrr": sum(1 / r_ for r_ in ranks if r_) / n,
            "misses": misses}


def abstention_rate(qa: FinanceQA, questions=None) -> float:
    questions = questions or json.loads((EVAL_DIR / "out_of_scope.json").read_text())
    return sum(qa.answer(q).abstained for q in questions) / len(questions)


def build_truth() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw statement with TRUE categories, plus the canonical frame loaded through finrag."""
    raw = sample_data.generate()
    df = load_statement(raw.drop(columns="true_category"))
    truth = raw.copy()
    truth["debit"] = pd.to_numeric(truth["Debit"], errors="coerce").fillna(0.0)
    truth["credit"] = pd.to_numeric(truth["Credit"], errors="coerce").fillna(0.0)
    truth["month"] = truth["Date"].str[:7]
    truth["merchant_key"] = truth["Description"].str.upper()
    return truth, df


def analytics_cases(truth: pd.DataFrame) -> list[tuple[str, str, float | None, str | None]]:
    """(question, expected_intent, expected_number, must_contain_text)."""
    d = truth[truth["debit"] > 0]
    spend = d[d["true_category"] != "Investments"]
    cat = lambda c, m=None: float(d[(d.true_category == c) & ((d.month == m) if m else True)].debit.sum())
    swiggy_jun = float(d[d.Description.str.contains("SWIGGY") & (d.month == "2025-06")].debit.sum())
    income = float(truth.credit.sum())
    tot_spend = float(spend.debit.sum())
    n_months = truth.month.nunique()
    return [
        ("How much did I spend on Swiggy in June?", "spend_total", swiggy_jun, None),
        ("How much did I spend on groceries?", "spend_total", cat("Groceries"), None),
        ("What did I spend on rent in March?", "spend_total", cat("Rent", "2026-03"), None),
        ("What is my average monthly spend on food?", "avg_monthly", cat("Food & Dining") / n_months, None),
        ("What was my total income?", "income", income, None),
        ("What is my savings rate?", "savings_rate", None, f"{(income - tot_spend) / income:.1%}"),
        ("Any unusual transactions?", "anomalies", 65_000.0, "Croma"),
        ("What subscriptions do I have?", "recurring", None, "Netflix"),
        ("How much have I invested under 80C?", "tax_summary", 144_000.0, None),
        ("Which are my top 3 merchants?", "top_merchants", None, "Landlord"),
        ("What was my largest expense?", "largest_txn", 65_000.0, "Croma"),
        ("Compare shopping in October vs September", "mom_change", None, "September 2025"),
    ]


def analytics_accuracy(qa: FinanceQA, truth: pd.DataFrame) -> tuple[float, list]:
    results = []
    for q, intent, number, text in analytics_cases(truth):
        a = qa.answer(q)
        ok_intent = a.intent == intent
        ok_num = number is None or fmt_inr(number) in a.text
        ok_text = text is None or text in a.text
        results.append((q, ok_intent and ok_num and ok_text, a.intent, intent))
    return sum(r[1] for r in results) / len(results), results


def main() -> None:
    chunks = load_policy_chunks(DEFAULT_POLICY_DIR)
    para = json.loads((EVAL_DIR / "policy_paraphrase_eval.json").read_text())
    lines = ["# Evaluation results", ""]
    all_misses = {}
    for title, cases in (("1a. Policy retrieval: standard questions", None),
                         ("1b. Policy retrieval: held-out paraphrased questions", para)):
        lines += [f"## {title}", "", "| Retriever | Query expansion | n | hit@1 | hit@3 | MRR |", "|---|---|---|---|---|---|"]
        for mode in ("bm25", "dense", "hybrid"):
            for expand in (False, True):
                m = retrieval_metrics(mode, chunks, cases, expand)
                name = {"bm25": "BM25", "dense": "TF-IDF vectors", "hybrid": "Hybrid (RRF)"}[mode]
                lines.append(f"| {name} | {'yes' if expand else 'no'} | {m['n']} | {m['hit@1']:.0%} | "
                             f"{m['hit@3']:.0%} | {m['mrr']:.3f} |")
                if mode == "hybrid" and expand:
                    all_misses[title] = m["misses"]
        lines.append("")
    lines.pop()
    lines.append("")
    truth, df = build_truth()
    qa = FinanceQA(df)
    ab = abstention_rate(qa)
    acc, res = analytics_accuracy(qa, truth)
    lines += [f"## 2. Abstention on out-of-scope questions: **{ab:.0%}**", "",
              f"## 3. Analytics end-to-end accuracy (intent + exact figure): **{acc:.0%}** ({sum(r[1] for r in res)}/{len(res)})", ""]
    for q, ok, got, want in res:
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {q} (intent {got}, expected {want})")
    for title, hm in all_misses.items():
        lines += ["", f"## Misses, {title} (hybrid + expansion, rank > 3 or absent)", ""]
        lines += [f"- {q} -> rank {r}, top hit: {t}" for q, r, t in hm] or ["- none"]
    report = "\n".join(lines)
    print(report)
    if "--write" in sys.argv:
        (EVAL_DIR / "results.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
