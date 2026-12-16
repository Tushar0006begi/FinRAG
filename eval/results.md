# Evaluation results

## 1a. Policy retrieval: standard questions

| Retriever | Query expansion | n | hit@1 | hit@3 | MRR |
|---|---|---|---|---|---|
| BM25 | no | 31 | 90% | 94% | 0.927 |
| BM25 | yes | 31 | 94% | 97% | 0.960 |
| TF-IDF vectors | no | 31 | 90% | 94% | 0.927 |
| TF-IDF vectors | yes | 31 | 94% | 97% | 0.960 |
| Hybrid (RRF) | no | 31 | 90% | 94% | 0.927 |
| Hybrid (RRF) | yes | 31 | 94% | 97% | 0.960 |

## 1b. Policy retrieval: held-out paraphrased questions

| Retriever | Query expansion | n | hit@1 | hit@3 | MRR |
|---|---|---|---|---|---|
| BM25 | no | 14 | 71% | 79% | 0.786 |
| BM25 | yes | 14 | 93% | 100% | 0.964 |
| TF-IDF vectors | no | 14 | 71% | 86% | 0.792 |
| TF-IDF vectors | yes | 14 | 93% | 100% | 0.964 |
| Hybrid (RRF) | no | 14 | 71% | 79% | 0.786 |
| Hybrid (RRF) | yes | 14 | 93% | 100% | 0.964 |

## 2. Abstention on out-of-scope questions: **100%**

## 3. Analytics end-to-end accuracy (intent + exact figure): **100%** (12/12)

- PASS: How much did I spend on Swiggy in June? (intent spend_total, expected spend_total)
- PASS: How much did I spend on groceries? (intent spend_total, expected spend_total)
- PASS: What did I spend on rent in March? (intent spend_total, expected spend_total)
- PASS: What is my average monthly spend on food? (intent avg_monthly, expected avg_monthly)
- PASS: What was my total income? (intent income, expected income)
- PASS: What is my savings rate? (intent savings_rate, expected savings_rate)
- PASS: Any unusual transactions? (intent anomalies, expected anomalies)
- PASS: What subscriptions do I have? (intent recurring, expected recurring)
- PASS: How much have I invested under 80C? (intent tax_summary, expected tax_summary)
- PASS: Which are my top 3 merchants? (intent top_merchants, expected top_merchants)
- PASS: What was my largest expense? (intent largest_txn, expected largest_txn)
- PASS: Compare shopping in October vs September (intent mom_change, expected mom_change)

## Misses, 1a. Policy retrieval: standard questions (hybrid + expansion, rank > 3 or absent)

- What is not covered by health insurance? -> rank 4, top hit: tax_deductions.md › Section 80D health insurance

## Misses, 1b. Policy retrieval: held-out paraphrased questions (hybrid + expansion, rank > 3 or absent)

- none
