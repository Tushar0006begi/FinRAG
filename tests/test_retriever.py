import pytest

from finrag.chunking import _split_long, load_policy_chunks
from finrag.evaluate import retrieval_metrics
from finrag.qa import DEFAULT_POLICY_DIR
from finrag.retriever import BM25, HybridRetriever, stem, tokenize


@pytest.fixture(scope="module")
def policy_chunks():
    return load_policy_chunks(DEFAULT_POLICY_DIR)


def test_policy_chunks_well_formed(policy_chunks):
    assert len(policy_chunks) >= 25
    assert len({c.id for c in policy_chunks}) == len(policy_chunks)
    assert all(c.heading and c.text.startswith(c.heading) for c in policy_chunks)
    assert max(len(c.text.split()) for c in policy_chunks) <= 130


def test_split_long_keeps_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    parts = _split_long(text, 40)
    assert len(parts) > 1 and all(len(p.split()) <= 40 for p in parts)
    assert " ".join(parts) == text


def test_tokenize_and_stem():
    assert tokenize("What is the waiting period for claims?") == ["wait", "period", "claim"]
    assert stem("policies") == "policy" and stem("class") == "class"


def test_bm25_prefers_rare_matching_term():
    docs = [["tax", "deduction"], ["tax", "slab"], ["elss", "lockin"]]
    s = BM25().fit(docs).scores(["elss"])
    assert s.argmax() == 2 and s[0] == 0


@pytest.mark.parametrize("q,expected", [
    ("What is the waiting period for pre-existing diseases?", "health_insurance_terms.md › Waiting periods"),
    ("ELSS lock-in", "tax_deductions.md › ELSS funds and lock-in"),
    ("new tax regime slabs", "income_tax_regimes.md › New tax regime slabs"),
])
def test_top_hit(policy_chunks, q, expected):
    top = HybridRetriever(policy_chunks).search(q, k=1)[0]
    assert top.chunk.label == expected


def test_short_query_still_in_top3(policy_chunks):
    # A 3-word query is ambiguous for lexical methods; the right section must still be near the top.
    labels = [h.chunk.label for h in HybridRetriever(policy_chunks).search("new regime slabs", k=3)]
    assert "income_tax_regimes.md › New tax regime slabs" in labels


def test_kind_filter(qa):
    hits = qa.retriever.search("Swiggy", k=5, kinds={"txn"})
    assert hits and all(h.chunk.kind == "txn" for h in hits)
    assert all(h.chunk.kind == "policy" for h in qa.retriever.search("deduction", k=3, kinds={"policy"}))


def test_no_overlap_returns_nothing(policy_chunks):
    assert HybridRetriever(policy_chunks).search("zzzzqqq xylophone", k=3) == []


def test_invalid_mode(policy_chunks):
    with pytest.raises(ValueError):
        HybridRetriever(policy_chunks, mode="magic")


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retrieval_quality_floor(mode):
    m = retrieval_metrics(mode)
    assert m["hit@3"] >= 0.90 and m["hit@1"] >= 0.80 and m["mrr"] >= 0.85


def test_query_expansion_bridges_vocabulary_gap(policy_chunks):
    q = "How much should I keep aside for a rainy day?"
    off = HybridRetriever(policy_chunks, expand=False).search(q, k=3)
    on = HybridRetriever(policy_chunks, expand=True).search(q, k=3)
    assert on[0].chunk.label == "savings_basics.md › Emergency fund"
    assert off[0].chunk.label != on[0].chunk.label


def test_expand_query_noop_when_no_match():
    from finrag.retriever import expand_query
    assert expand_query("What is the PPF maturity period?") == "What is the PPF maturity period?"


def test_paraphrase_quality_floor():
    import json
    from finrag.evaluate import EVAL_DIR
    cases = json.loads((EVAL_DIR / "policy_paraphrase_eval.json").read_text())
    m = retrieval_metrics("hybrid", cases=cases)
    assert m["hit@3"] >= 0.90 and m["hit@1"] >= 0.85
