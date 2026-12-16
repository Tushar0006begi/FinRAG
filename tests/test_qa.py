import pytest

from finrag.evaluate import abstention_rate, analytics_accuracy, build_truth
from finrag.ingest import load_statement
from finrag.llm import build_prompt
from finrag.qa import FinanceQA
from finrag.utils import fmt_inr


def test_numbers_in_answers_are_exact(qa, truth):
    d = truth[truth.debit > 0]
    expected = d[(d.true_category == "Groceries")].debit.sum()
    assert fmt_inr(expected) in qa.answer("How much did I spend on groceries?").text


def test_policy_answer_cites_source(qa):
    a = qa.answer("What is the free look period for life insurance?")
    assert a.route == "policy" and not a.abstained
    assert "30 days" in a.text and "term_life_insurance.md" in a.text
    assert a.sources and a.sources[0]["kind"] == "policy"


def test_hybrid_answer_has_figures_and_rule(qa):
    a = qa.answer("How much have I invested under 80C and how much room is left?")
    assert a.route == "hybrid"
    assert "₹1,44,000" in a.text and "₹6,000" in a.text      # from the statement
    assert "₹1,50,000" in a.text and "tax_deductions.md" in a.text   # from the policy doc
    assert a.table is not None


@pytest.mark.parametrize("q", ["What is the capital of France?", "Write me a poem about the monsoon", "asdf qwerty"])
def test_abstains_out_of_scope(qa, q):
    a = qa.answer(q)
    assert a.abstained and "won't guess" in a.text and not a.sources


def test_empty_result_message(qa):
    a = qa.answer("How much did I spend on Uber in January 2020?")
    assert "no matching" in a.text.lower()


def test_lookup_uses_retrieval(qa):
    a = qa.answer("find the laptop purchase")
    assert "CROMA" in a.table.iloc[0]["transaction"] and a.sources[0]["kind"] == "txn"


def test_end_to_end_eval_suites_pass():
    truth, df = build_truth()
    q = FinanceQA(df)
    acc, results = analytics_accuracy(q, truth)
    assert acc == 1.0, [r for r in results if not r[1]]
    assert abstention_rate(q) == 1.0


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, question, facts, contexts):
        self.calls.append((question, facts, contexts))
        return "LLM ANSWER"


class BrokenLLM:
    def generate(self, *a):
        raise RuntimeError("network down")


def test_llm_receives_facts_and_context_and_is_used(df):
    llm = FakeLLM()
    a = FinanceQA(df, llm=llm).answer("How much have I invested under 80C?")
    assert a.used_llm and a.text == "LLM ANSWER"
    _, facts, contexts = llm.calls[0]
    assert "₹1,44,000" in facts and contexts and "80C" in contexts[0][1]


def test_llm_not_called_when_abstaining(df):
    llm = FakeLLM()
    a = FinanceQA(df, llm=llm).answer("What is the capital of France?")
    assert a.abstained and not llm.calls


def test_llm_failure_falls_back_to_template(df):
    a = FinanceQA(df, llm=BrokenLLM()).answer("Any unusual transactions?")
    assert not a.used_llm and "Croma" in a.text


def test_prompt_contains_all_parts():
    p = build_prompt("Q?", "fact one", [("doc › head", "rule text")])
    assert "Q?" in p and "fact one" in p and "[doc › head] rule text" in p


def test_works_on_uploaded_style_csv(tmp_path, raw):
    path = tmp_path / "bank.csv"
    raw.drop(columns="true_category").rename(columns={"Debit": "Withdrawal Amt.", "Credit": "Deposit Amt.",
                                                       "Description": "Narration"}).to_csv(path, index=False)
    a = FinanceQA(load_statement(path)).answer("What is my savings rate?")
    assert "28.9%" in a.text
