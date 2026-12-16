"""Streamlit UI:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from finrag import analytics as A
from finrag.ingest import load_statement
from finrag.llm import default_llm
from finrag.qa import FinanceQA
from finrag.sample_data import generate
from finrag.utils import fmt_inr

st.set_page_config(page_title="FinRAG: statement + policy Q&A", page_icon="₹", layout="wide")
SAMPLE = Path(__file__).parent / "data" / "sample_statement.csv"


@st.cache_data
def load(uploaded_bytes: bytes | None, name: str | None):
    if uploaded_bytes is not None:
        import io
        import tempfile
        if (name or "").lower().endswith(".pdf"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(uploaded_bytes)
            return load_statement(f.name)
        return load_statement(pd.read_csv(io.BytesIO(uploaded_bytes)))
    if SAMPLE.exists():
        return load_statement(SAMPLE)
    return load_statement(generate().drop(columns="true_category"))


@st.cache_resource
def build_qa(_df, key: str):
    return FinanceQA(_df, llm=default_llm())


st.title("₹ FinRAG: ask your bank statement and the tax/insurance rulebook")
with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload a statement (CSV or text PDF)", type=["csv", "pdf"])
    st.caption("CSV needs Date, Description/Narration, Debit/Withdrawal, Credit/Deposit columns; PDFs must be text-based (not scanned). "
               "Without an upload, a synthetic Apr 2025 – Mar 2026 statement is used. Data never leaves this app.")
    try:
        df = load(up.getvalue() if up else None, up.name if up else None)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    qa = build_qa(df, f"{len(df)}-{df['date'].min()}-{df['date'].max()}-{df['debit'].sum()}")
    st.metric("Transactions", len(df))
    st.caption("Answer mode: " + ("Claude (natural language)" if qa.llm else "built-in templates (no API key)"))

ask_tab, dash_tab, data_tab = st.tabs(["Ask", "Dashboard", "Transactions"])

with ask_tab:
    examples = ["How much did I spend on Swiggy in June?", "Any unusual transactions?",
                "What subscriptions do I have?", "How much have I invested under 80C and how much room is left?",
                "What is the waiting period for pre-existing diseases?", "Compare food spending in October vs September"]
    cols = st.columns(3)
    for i, ex in enumerate(examples):
        if cols[i % 3].button(ex, key=f"ex{i}"):
            st.session_state["q"] = ex
    q = st.text_input("Your question", key="q")
    if q:
        a = qa.answer(q)
        st.caption(f"route: {a.route} · intent: {a.intent}" + (" · abstained" if a.abstained else ""))
        st.markdown(a.text)
        if a.table is not None:
            st.dataframe(a.table, use_container_width=True, hide_index=True)
        if a.sources:
            with st.expander("Sources"):
                for s in a.sources:
                    st.write(f"- {s['label']} ({s['kind']})")

with dash_tab:
    ms = A.monthly_summary(df)
    total = A.savings_rate(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Income", fmt_inr(total["income"]))
    c2.metric("Spending", fmt_inr(total["spending"]))
    c3.metric("Invested", fmt_inr(total["invested"]))
    c4.metric("Savings rate", f"{total['rate']:.1%}" if total["rate"] is not None else "n/a")
    st.subheader("Income vs spending by month")
    st.bar_chart(ms[["income", "spending"]])
    left, right = st.columns(2)
    with left:
        st.subheader("Spending by category")
        st.bar_chart(A.category_breakdown(df).set_index("category")["amount"])
    with right:
        st.subheader("Top merchants")
        st.dataframe(A.top_merchants(df, n=8), hide_index=True, use_container_width=True)
    st.subheader("Recurring payments")
    st.dataframe(A.detect_recurring(df), hide_index=True, use_container_width=True)
    st.subheader("Unusual transactions")
    st.dataframe(A.detect_anomalies(df), hide_index=True, use_container_width=True)
    st.subheader("Tax-saving sections (old regime)")
    st.dataframe(A.tax_summary(df), hide_index=True, use_container_width=True)

with data_tab:
    st.dataframe(df[["date", "description", "merchant", "category", "debit", "credit", "balance"]],
                 hide_index=True, use_container_width=True)
