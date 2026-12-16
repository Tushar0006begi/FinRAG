"""Turn policy documents and the statement into retrievable chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .analytics import category_breakdown, monthly_summary
from .utils import fmt_inr, month_label


@dataclass
class Chunk:
    id: str
    text: str
    kind: str                # 'policy' | 'summary' | 'txn'
    source: str              # file name or 'statement'
    heading: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.source} › {self.heading}" if self.heading else self.source


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _split_long(text: str, max_words: int) -> list[str]:
    """Split on sentence boundaries into pieces of <= max_words (sentences are never cut)."""
    if len(text.split()) <= max_words:
        return [text]
    sentences, parts, cur = re.split(r"(?<=[.!?])\s+", text), [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            parts.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        parts.append(" ".join(cur))
    return parts


def load_policy_chunks(policy_dir: str | Path, max_words: int = 120) -> list[Chunk]:
    """One chunk per '## heading' section; the heading is kept inside the text so it is searchable."""
    chunks: list[Chunk] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = next((l[2:].strip() for l in lines if l.startswith("# ")), path.stem)
        sections: list[tuple[str, list[str]]] = []
        for line in lines:
            if line.startswith("## "):
                sections.append((line[3:].strip(), []))
            elif sections and not line.startswith("#"):
                sections[-1][1].append(line)
        for heading, body in sections:
            text = " ".join(l.strip() for l in body if l.strip())
            if not text:
                continue
            for i, piece in enumerate(_split_long(text, max_words)):
                suffix = f"-{i + 1}" if i else ""
                chunks.append(Chunk(id=f"{path.stem}#{_slug(heading)}{suffix}", kind="policy",
                                    source=path.name, heading=heading,
                                    text=f"{heading}. {piece}", meta={"doc_title": title, "body": piece}))
    return chunks


def build_summary_chunks(df: pd.DataFrame) -> list[Chunk]:
    """One natural-language summary per month, so questions like 'how was March' can retrieve it."""
    ms = monthly_summary(df)
    chunks = []
    for month, row in ms.iterrows():
        top = category_breakdown(df, month=month).head(4)
        cats = ", ".join(f"{r.category} {fmt_inr(r.amount)}" for r in top.itertuples())
        rate = "n/a" if row.savings_rate != row.savings_rate else f"{row.savings_rate:.0%}"
        text = (f"{month_label(month)} summary: income {fmt_inr(row.income)}, spending {fmt_inr(row.spending)}, "
                f"invested {fmt_inr(row.invested)}, savings rate {rate}. Top spending categories: {cats}.")
        chunks.append(Chunk(id=f"summary-{month}", text=text, kind="summary", source="statement",
                            heading=month_label(month), meta={"month": month}))
    return chunks


def build_transaction_chunks(df: pd.DataFrame) -> list[Chunk]:
    chunks = []
    for r in df.itertuples():
        amt = fmt_inr(r.debit if r.direction == "debit" else r.credit)
        text = f"{r.date:%Y-%m-%d} {r.description} | {r.merchant} | {r.category} | {r.direction} {amt}"
        chunks.append(Chunk(id=r.txn_id, text=text, kind="txn", source="statement", heading=r.merchant,
                            meta={"date": f"{r.date:%Y-%m-%d}", "amount": float(abs(r.amount)),
                                  "direction": r.direction, "category": r.category, "month": r.month}))
    return chunks
