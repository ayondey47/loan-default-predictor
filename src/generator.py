import numpy as np
import pandas as pd


def generate_loans(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    credit_score = rng.integers(300, 851, n)
    annual_income = rng.uniform(20_000, 200_000, n)
    loan_amount = rng.uniform(1_000, 40_000, n)
    loan_term = rng.choice([36, 60], n)
    employment_years = rng.uniform(0, 30, n)
    debt_to_income = rng.uniform(0.0, 0.6, n)
    num_open_accounts = rng.integers(1, 21, n)
    num_derogatory_marks = rng.integers(0, 6, n)
    home_ownership = rng.choice(["RENT", "OWN", "MORTGAGE"], n, p=[0.45, 0.15, 0.40])
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "major_purchase", "other"],
        n, p=[0.50, 0.20, 0.15, 0.15],
    )
    log_odds = (
        -6.1
        + (700 - credit_score) * 0.010
        + (loan_amount / np.where(annual_income == 0, 1, annual_income)) * 3.0
        + debt_to_income * 4.0
        + num_derogatory_marks * 0.8
        - employment_years * 0.05
        + (home_ownership == "RENT").astype(float) * 0.5
        + rng.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    defaulted = (rng.uniform(0, 1, n) < prob).astype(int)
    return pd.DataFrame({
        "credit_score": credit_score,
        "annual_income": annual_income.round(2),
        "loan_amount": loan_amount.round(2),
        "loan_term": loan_term,
        "employment_years": employment_years.round(1),
        "debt_to_income": debt_to_income.round(3),
        "num_open_accounts": num_open_accounts,
        "num_derogatory_marks": num_derogatory_marks,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "defaulted": defaulted,
    })
