# Portfolio kit: FinRAG

Copy-paste material for your resume, LinkedIn, GitHub and interviews. Every number below is measured by the
repo's own tests/eval (`pytest`, `python -m finrag.evaluate`), so you can defend it live.

## Resume bullets (pick 3–4)
- Built **FinRAG**, a personal-finance assistant that answers questions over bank statements (CSV and PDF) *and* Indian tax/insurance rules by combining **hybrid retrieval (BM25 + TF-IDF, Reciprocal Rank Fusion)** with a deterministic pandas analytics layer; 92 automated tests.
- Designed a **hallucination-safe architecture**: every rupee figure comes from tested analytics code while the retriever supplies cited policy passages; answers abstain when no relevant source exists (5/5 out-of-scope questions refused).
- Created a **ground-truth evaluation harness**: synthetic 479-transaction statement with known labels; categoriser ≥99% accurate, analytics answers 12/12 exact vs independently computed values, policy retrieval **hit@3 97%** (standard) and **100%** (held-out paraphrases) after domain query expansion (up from 79%).
- Implemented **spending analytics** (recurring-payment detection, IQR anomaly detection, savings rate, 80C/80D/NPS tracker) and an **old-vs-new tax regime estimator**, surfaced in a Streamlit dashboard.
- Built a text-PDF statement parser (multi-page, wrapped lines, balance-delta debit/credit inference) verified by a round-trip test against the CSV pipeline.

## One-paragraph project description (GitHub / portfolio site)
FinRAG lets you ask plain-English questions about your own bank statement and the tax and insurance rules that apply
to it. A router decides whether a question needs analytics, document retrieval, or both. Analytics are computed
exactly with pandas; policy answers come from a hybrid BM25 + vector retriever with citations, and the system
refuses to guess when nothing relevant is found. An optional Claude integration rewrites computed facts into natural
language without being allowed to invent numbers. Includes a Streamlit dashboard, CLI, and an evaluation suite.

## LinkedIn "Featured" blurb
RAG + analytics for personal finance: ask "How much have I invested under 80C and how much room is left?" and get exact
figures from your statement plus the cited tax rule. Python · pandas · scikit-learn · Streamlit · pytest · Claude API (optional).

## Interview talking points
1. **Why hybrid, and why not let the LLM do the maths?** LLMs are unreliable at arithmetic over many rows. Tools compute, retrieval grounds rules, the LLM only phrases. Tests assert exact ₹ values.
2. **How did you evaluate it?** Synthetic data with true labels; metrics hit@k/MRR; separate held-out paraphrase set; abstention test. Be candid that the eval was author-written.
3. **What did the ablation show?** On a 32-chunk corpus BM25, vectors and hybrid tie; the real gain came from query expansion (79% → 100% hit@3 on paraphrases). Hybrid should matter more as the corpus grows. This honesty reads as maturity.
4. **Failure mode you found:** vocabulary gaps ("not covered" vs "exclusions"). Fixes: synonym expansion now; neural embeddings next (adapter already in `retriever.py`).
5. **Anomaly detection choice:** reference group = merchant if enough history, else category, using Q3 + 3·IQR; avoids flagging petrol in a "Transport" category dominated by cheap rides.
6. **Privacy:** runs locally; with the LLM option only computed facts and policy text leave the machine, not raw rows.

## Demo script (2 minutes)
1. Dashboard: income vs spending, recurring payments, unusual transaction (₹65,000 laptop).
2. Ask: "How much did I spend on Swiggy in June?" → exact figure + evidence table.
3. Ask: "How much have I invested under 80C and how much room is left?" → statement figures + cited rule.
4. Ask: "Which tax regime is better for me?" → ₹0 vs ₹67,080 estimate with caveats.
5. Ask: "What is the capital of France?" → refuses instead of guessing.
6. Upload a PDF statement to show parsing.

## Suggested repo polish
Add 2–3 dashboard screenshots to the README, pin dependency versions, and add a GitHub Actions workflow that runs `pytest`.
