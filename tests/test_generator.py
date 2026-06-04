import pandas as pd
from src.generator import generate_loans

def test_returns_dataframe():
    df = generate_loans(100)
    assert isinstance(df, pd.DataFrame)

def test_correct_row_count():
    df = generate_loans(200)
    assert len(df) == 200

def test_required_columns():
    df = generate_loans(100)
    expected = {"credit_score","annual_income","loan_amount","loan_term",
                "employment_years","debt_to_income","num_open_accounts",
                "num_derogatory_marks","home_ownership","loan_purpose","defaulted"}
    assert expected.issubset(set(df.columns))

def test_default_rate_realistic():
    df = generate_loans(2000, seed=42)
    rate = df["defaulted"].mean()
    assert 0.10 <= rate <= 0.35

def test_credit_score_range():
    df = generate_loans(500)
    assert df["credit_score"].between(300, 850).all()

def test_reproducible():
    df1 = generate_loans(100, seed=1)
    df2 = generate_loans(100, seed=1)
    assert df1["defaulted"].equals(df2["defaulted"])
