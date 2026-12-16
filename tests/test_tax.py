import pytest

from finrag.tax import compare_regimes, new_regime_tax, old_regime_tax, slab_tax, NEW_SLABS


def test_slab_math():
    assert slab_tax(800_000, NEW_SLABS) == pytest.approx(20_000)
    assert slab_tax(1_500_000, NEW_SLABS) == pytest.approx(20_000 + 40_000 + 45_000)


def test_new_regime_zero_tax_up_to_12_75_lakh_salaried():
    assert new_regime_tax(1_275_000)["tax"] == 0           # 12.75L - 75k std = 12L -> rebate
    assert new_regime_tax(1_000_000)["tax"] == 0


def test_new_regime_marginal_relief():
    r = new_regime_tax(1_285_000)                           # taxable 12.1L; slab tax 16k > 10k excess
    assert r["tax"] == pytest.approx(10_000 * 1.04)


def test_new_regime_high_income():
    r = new_regime_tax(2_575_000)                           # taxable 25L
    base = 20_000 + 40_000 + 60_000 + 80_000 + 100_000 + 30_000
    assert r["tax"] == pytest.approx(base * 1.04)


def test_old_regime_with_deductions_and_caps():
    r = old_regime_tax(1_020_000, d80c=144_000, d80ccd1b=48_000, d80d=18_000)
    assert r["taxable"] == 760_000
    assert r["tax"] == pytest.approx((12_500 + 52_000) * 1.04)
    capped = old_regime_tax(1_020_000, d80c=900_000)         # 80C is capped at 1.5L
    assert capped["deductions"] == 150_000


def test_old_regime_rebate_up_to_5_lakh():
    assert old_regime_tax(550_000)["tax"] == 0               # taxable exactly 5L


def test_compare_picks_cheaper():
    c = compare_regimes(1_020_000, 144_000, 48_000, 18_000)
    assert c.better == "new" and c.saving == pytest.approx(c.old["tax"])
    heavy = compare_regimes(3_000_000, 150_000, 50_000, 25_000, other=500_000)
    assert heavy.better in {"old", "new"} and heavy.saving >= 0


def test_qa_regime_answer(qa):
    a = qa.answer("Which tax regime is better for me?")
    assert a.route == "hybrid" and a.intent == "regime_compare"
    assert "₹10,20,000" in a.text and "new regime" in a.text and a.table is not None
    assert "regime" in a.text.lower() and "income_tax_regimes.md" in a.text   # policy passage cited too


def test_generic_regime_question_stays_policy(qa):
    assert qa.answer("Which tax regime should I choose?").route == "policy"
