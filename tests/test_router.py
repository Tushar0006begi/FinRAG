import pytest

from finrag.router import parse_question


@pytest.mark.parametrize("q,route,intent", [
    ("How much did I spend on Swiggy in June?", "analytics", "spend_total"),
    ("Where does my money go?", "analytics", "category_breakdown"),
    ("What subscriptions do I have?", "analytics", "recurring"),
    ("Any unusual transactions?", "analytics", "anomalies"),
    ("What is my savings rate?", "analytics", "savings_rate"),
    ("What was my biggest expense?", "analytics", "largest_txn"),
    ("Top 3 merchants", "analytics", "top_merchants"),
    ("Compare food spending in October vs September", "analytics", "mom_change"),
    ("find the laptop purchase", "analytics", "lookup"),
    ("What is the waiting period for pre-existing diseases?", "policy", "policy"),
    ("What is the maximum deduction under 80C?", "policy", "policy"),
    ("How much health insurance premium can I claim under 80D for my parents?", "policy", "policy"),
    ("How much have I invested under 80C and how much room is left?", "hybrid", "tax_summary"),
    ("Am I using my full 80D limit?", "hybrid", "tax_summary"),
    ("What is the capital of France?", "policy", "policy"),
])
def test_route_and_intent(df, q, route, intent):
    p = parse_question(q, df)
    assert (p.route, p.intent) == (route, intent)


def test_entities(df):
    p = parse_question("How much did I spend on Swiggy in June?", df)
    assert p.merchant == "Swiggy" and p.months == ["2025-06"] and p.category is None
    p = parse_question("groceries in march", df)
    assert p.category == "Groceries" and p.months == ["2026-03"]          # March only exists in 2026
    p = parse_question("spend in March 2026 vs April 2025", df)
    assert p.months == ["2026-03", "2025-04"]
    assert parse_question("Top 7 merchants", df).n == 7


def test_may_verb_is_not_a_month(df):
    assert parse_question("I may want to know my spend", df).months == []
    assert parse_question("What did I spend in May?", df).months == ["2025-05"]


def test_last_month_is_latest_in_data(df):
    assert parse_question("what did I spend last month", df).months == ["2026-03"]
