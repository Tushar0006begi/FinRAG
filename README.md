# FinRAG: Personal Finance Q&A over Bank Statements + Tax/Insurance Policies

Ask questions in plain English about **your own transactions** *and* **the rules that apply to them**:

> *"How much have I invested under 80C and how much room is left?"* → exact figures from your statement **plus** the cited 80C rule.
> *"Any unusual transactions?"* → flags the ₹65,000 laptop purchase.
> *"Which tax regime is better for me?"* → estimates tax under both regimes from your salary credits and deductions (₹0 new vs ₹67,080 old on the sample data).
> *"What is the waiting period for pre-existing diseases?"* → answer from the insurance guide, with a source citation.

It combines **retrieval (RAG)** over policy documents and transaction chunks with **deterministic analytics** for every number, so figures are never hallucinated.

## Architecture

```
question ─► router (rules) ─┬─ analytics ─► pandas tools (totals, recurring, anomalies, tax) ─┐
                            ├─ policy ────► hybrid retriever (BM25 + vectors, RRF) ─► cited passage ─┤► answer
                            └─ hybrid ────► both                                                      │
                                                  (optional) Claude rewrites facts + passages ◄───────┘
```

| Module | Role |
|---|---|
| `finrag/ingest.py` | Load any bank CSV (column aliases, `1,234.50` amounts, dd/mm dates), rule-based categorisation + merchant normalisation, tax-section tagging |
| `finrag/analytics.py` | Monthly summary, savings rate, category/merchant breakdowns, recurring-payment detection, IQR anomaly detection, 80C/80D/NPS tracker |
| `finrag/pdf_ingest.py` | Parses text-based PDF statements (multi-page, wrapped lines, Dr/Cr or balance-delta direction) |
| `finrag/chunking.py` | Policy docs split by heading; monthly summary chunks; one chunk per transaction |
| `finrag/retriever.py` | BM25 + TF-IDF vectors fused by Reciprocal Rank Fusion, plus domain query expansion; pluggable dense backend (sentence-transformers adapter included) |
| `finrag/router.py` | Route (analytics / policy / hybrid), intent, month/category/merchant extraction |
| `finrag/tax.py` | Old vs new regime tax estimate (FY 2025-26 slabs, 87A rebate, marginal relief, 80C/80D/NPS caps) |
| `finrag/qa.py` | Orchestration, abstention when nothing relevant is found, optional LLM rewrite with safe fallback |
| `finrag/llm.py` | Optional Claude integration (set `ANTHROPIC_API_KEY`) |
| `finrag/evaluate.py` | Retrieval metrics, abstention test, analytics ground-truth test |
| `app.py` | Streamlit UI: Ask / Dashboard / Transactions |

## Quick start

```bash
pip install -r requirements.txt
python -m finrag.sample_data                  # writes data/sample_statement.csv
python -m finrag.cli "Any unusual transactions?"
streamlit run app.py                          # upload your own CSV in the sidebar
pytest                                        # 92 tests
python -m finrag.evaluate --write             # regenerates eval/results.md
```

Optional natural-language answers: `pip install anthropic` and `export ANTHROPIC_API_KEY=...`
(override model with `FINRAG_MODEL`). Without a key the app uses templated answers, so everything works offline.

## Results (see `eval/results.md`)

| Check | Result |
|---|---|
| Policy retrieval, 31 standard questions (with query expansion) | hit@1 **94%**, hit@3 **97%**, MRR **0.960** (was 90% / 94% / 0.927 without) |
| Held-out paraphrased questions (14) | hit@3 **100%** with expansion vs **79%** without |
| Out-of-scope questions correctly refused | **100%** (5/5) |
| Analytics end-to-end (intent + exact ₹ figure vs independent ground truth) | **100%** (12/12) |
| Categoriser vs ground-truth labels (479 transactions) | ≥ 99% (tested) |
| Test suite | **92 passing** (ingest, analytics, tax calculator, retrieval, routing, QA, LLM fallback, UI smoke) |

### Design decisions

* **Numbers come from code, not the LLM.** Analytics are deterministic pandas functions; an LLM (optional) only rewords supplied facts. Tests assert exact rupee values.
* **Ground-truth testing.** The synthetic statement carries the *true* category of every row, and tests/evals compute expected answers independently of the code under test.
* **Abstention.** If the best policy passage is below a similarity floor, the system says it doesn't know instead of guessing (5/5 out-of-scope refused).
* **Savings definition.** Investments (SIP, PPF, ELSS, NPS) count as *saved*, not spent; savings rate = (income − spending) / income.
* **Privacy.** Runs locally; statements are never sent anywhere unless you enable the Claude option, and then only computed facts and policy passages are sent, not raw rows.

### Known limitations (honest notes)

* **Retrieval is still lexical.** Query expansion (a hand-written synonym list in `retriever.py`) closed most vocabulary gaps, but it was written by the same author as the eval questions, so gains are likely optimistic; one standard question (*"What is **not covered** by health insurance?"*) still ranks 4th. Neural embeddings (`SentenceTransformerDense`, adapter included, needs a model download) are the principled fix.
* **Small corpus.** With 32 policy chunks, BM25/vector/hybrid tie. The hybrid advantage appears only with larger document sets; extend `data/policies/` and rerun the eval.
* **Eval set is author-written** (same person wrote docs and questions), so it likely overstates real-world accuracy.
* **PDF parsing** handles text-based, one-line-per-transaction layouts only; scanned PDFs need OCR.
* **Rule-based categoriser and router** cover common Indian merchants and phrasings; unknown merchants land in "Other". Add rules in `ingest.RULES`, or swap in an ML/LLM classifier.
* **Policy documents are simplified summaries** (FY 2025-26 figures) for demonstration, **not tax or legal advice**. Verify against incometax.gov.in and your policy wording.
* The 80D limit assumes self/family under 60; the tracker assumes one financial year per statement.

## Ideas to extend (portfolio talking points)

1. Swap TF-IDF for embeddings and report the metric change in `eval/results.md`. See `PORTFOLIO.md` for resume bullets and a demo script.
2. Add OCR for scanned PDFs and duplicate-transaction detection.
3. Add an LLM-as-judge faithfulness score for generated answers.
4. Extend the regime calculator with HRA, home-loan interest and surcharge.
5. Cache chunk embeddings and persist the index (Chroma / FAISS / pgvector).
