import pandas as pd
import pytest

from finrag.ingest import categorize, load_statement
from finrag.utils import fmt_inr


def test_schema_and_counts(df, raw):
    for col in ["txn_id", "date", "description", "debit", "credit", "amount", "direction", "category",
                "merchant", "tax_section", "month"]:
        assert col in df.columns
    assert len(df) == len(raw)
    assert df["txn_id"].is_unique
    assert df["date"].is_monotonic_increasing


def test_categoriser_matches_ground_truth(df, raw):
    # Same ordering (stable date sort) => compare row by row
    assert (df["category"].values == raw["true_category"].values).mean() >= 0.99


def test_amount_balance_reconciliation(df, raw):
    # opening balance + sum(credit - debit) must equal the last reported balance
    assert df["amount"].sum() + 300_000 == pytest.approx(df["balance"].iloc[-1], abs=0.01)


@pytest.mark.parametrize("desc,credit,cat", [
    ("UPI/SWIGGY/123", False, "Food & Dining"),
    ("NEFT-ACME TECH-SALARY", True, "Salary"),
    ("ACH D- AXIS ELSS TAX SAVER SIP", False, "Investments"),   # ELSS must win over generic SIP
    ("STAR HEALTH INSURANCE PREMIUM", False, "Insurance"),
    ("COCA COLA DEPOT", False, "Other"),                         # 'OLA' inside 'COLA' must not match Ola
    ("SALARY REVERSAL", False, "Other"),                         # salary rule is credit-only
    ("RANDOM CREDIT FROM FRIEND", True, "Transfers In"),
])
def test_categorize_cases(desc, credit, cat):
    assert categorize(desc, credit)[0] == cat


def test_alias_columns_commas_and_bad_rows():
    raw = pd.DataFrame({
        "Txn Date": ["01/04/2025", "02/04/2025", "not a date", "03/04/2025"],
        "Narration": ["UPI/SWIGGY/1", "NEFT SALARY ACME", "JUNK", "ZERO ROW"],
        "Withdrawal Amt.": ["1,250.50", "", "10", "0"],
        "Deposit Amt.": ["", "85,000", "", "0"],
        "Closing Balance": ["1,000", "86,000", "1", "1"],
    })
    out = load_statement(raw)
    assert len(out) == 2 and out.attrs["dropped_rows"] == 2
    assert out.loc[0, "debit"] == pytest.approx(1250.50)
    assert out.loc[1, "credit"] == 85_000
    assert out.loc[0, "date"] == pd.Timestamp("2025-04-01")      # dd/mm/yyyy parsed day-first


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="missing required"):
        load_statement(pd.DataFrame({"foo": [1]}))


def test_fmt_inr_indian_grouping():
    assert fmt_inr(150000) == "₹1,50,000"
    assert fmt_inr(1234567) == "₹12,34,567"
    assert fmt_inr(999) == "₹999"
    assert fmt_inr(-4500.5, 2) == "-₹4,500.50"
