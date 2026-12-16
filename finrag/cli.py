"""Command line interface:  python -m finrag.cli [--csv FILE] ["question"]"""
from __future__ import annotations

import argparse
from pathlib import Path

from .ingest import load_statement
from .llm import default_llm
from .qa import FinanceQA

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_statement.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask questions about your bank statement and tax/insurance rules.")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--csv", default=str(SAMPLE))
    args = ap.parse_args()
    qa = FinanceQA(load_statement(args.csv), llm=default_llm())

    def ask(q: str) -> None:
        a = qa.answer(q)
        print(f"\n[{a.route} / {a.intent}]\n{a.text}")
        if a.table is not None:
            print("\n" + a.table.head(8).to_string(index=False))
        if a.sources:
            print("\nSources: " + ", ".join(s["label"] for s in a.sources[:4]))

    if args.question:
        ask(args.question)
        return
    print("Ask a question (blank line to quit).")
    while (q := input("\n> ").strip()):
        ask(q)


if __name__ == "__main__":
    main()
