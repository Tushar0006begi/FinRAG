import pandas as pd
import pytest

from finrag import sample_data
from finrag.ingest import load_statement
from finrag.qa import FinanceQA


@pytest.fixture(scope="session")
def raw():
    return sample_data.generate()


@pytest.fixture(scope="session")
def df(raw):
    return load_statement(raw.drop(columns="true_category"))


@pytest.fixture(scope="session")
def qa(df):
    return FinanceQA(df)


@pytest.fixture(scope="session")
def truth(raw):
    t = raw.copy()
    t["debit"] = pd.to_numeric(t["Debit"], errors="coerce").fillna(0.0)
    t["credit"] = pd.to_numeric(t["Credit"], errors="coerce").fillna(0.0)
    t["month"] = t["Date"].str[:7]
    return t
