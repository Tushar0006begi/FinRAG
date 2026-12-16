import pytest

from finrag import analytics as A


def test_total_spend_matches_independent_calc(df, truth):
    d = truth[truth.debit > 0]
    expected = d[d.true_category != "Investments"].debit.sum()
    assert A.total_spend(df)["total"] == pytest.approx(expected)


@pytest.mark.parametrize("cat", ["Rent", "Groceries", "Food & Dining", "Transport", "Insurance"])
def test_category_totals(df, truth, cat):
    d = truth[(truth.debit > 0) & (truth.true_category == cat)]
    assert A.total_spend(df, category=cat)["total"] == pytest.approx(d.debit.sum())


def test_month_filter_and_prefix(df, truth):
    d = truth[(truth.debit > 0) & (truth.true_category == "Rent")]
    assert A.total_spend(df, month="2025-07", category="Rent")["total"] == 22_000
    assert A.total_spend(df, month="2025", category="Rent")["total"] == d[d.month.str.startswith("2025")].debit.sum()


def test_investments_are_savings_not_spending(df):
    assert "Investments" not in A.category_breakdown(df)["category"].values
    assert A.total_spend(df, category="Investments")["total"] == 22_000 * 12


def test_monthly_summary_consistency(df):
    ms = A.monthly_summary(df)
    assert len(ms) == 12
    assert (ms["income"] - ms["spending"]).round(2).equals(ms["net_saved"].round(2))
    assert ms["savings_rate"].between(-1, 1).all()
    overall = A.savings_rate(df)
    assert overall["income"] == pytest.approx(ms["income"].sum())
    assert overall["spending"] == pytest.approx(ms["spending"].sum())


def test_category_shares_sum_to_one(df):
    assert A.category_breakdown(df)["share"].sum() == pytest.approx(1.0)


def test_recurring_finds_fixed_payments_and_ignores_variable(df):
    r = set(A.detect_recurring(df)["merchant"])
    assert {"Netflix", "Spotify", "Cult Fit", "Landlord", "LIC", "Jio"} <= r
    assert not ({"Swiggy", "Uber", "Amazon", "BigBasket", "MSEB Electricity"} & r)


def test_anomalies_find_planted_laptop_and_no_false_alarms(df):
    a = A.detect_anomalies(df)
    assert "Croma" in set(a["merchant"])
    assert a.loc[a["merchant"] == "Croma", "amount"].iat[0] == 65_000
    # nothing from the everyday high-volume merchants
    assert not ({"Swiggy", "Zomato", "Uber", "Landlord", "Petrol Pump"} & set(a["merchant"]))


def test_tax_summary_values(df):
    t = A.tax_summary(df).set_index("section")
    assert t.loc["80C", "claimed_from_statement"] == 144_000          # PPF 60k + ELSS 36k + LIC 48k
    assert t.loc["80C", "remaining"] == 6_000
    assert t.loc["80CCD(1B)", "claimed_from_statement"] == 48_000
    assert t.loc["80D", "claimed_from_statement"] == 18_000


def test_mom_change(df):
    r = A.mom_change(df, "2025-04", "2025-05", category="Rent")
    assert r["a"] == r["b"] == 22_000 and r["delta"] == 0 and r["pct"] == 0


def test_empty_filter_is_safe(df):
    r = A.total_spend(df, merchant="Nonexistent")
    assert r["total"] == 0 and r["count"] == 0


def test_top_merchants_sorted(df):
    t = A.top_merchants(df, n=3)
    assert t.iloc[0]["merchant"] == "Landlord" and t["amount"].is_monotonic_decreasing and len(t) == 3
