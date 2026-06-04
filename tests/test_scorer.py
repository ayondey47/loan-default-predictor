import pytest
import pandas as pd
from src.generator import generate_loans
from src.features import engineer_features, get_feature_columns, TARGET_COL
from src.model import train_model
from src.scorer import score_one, score_batch

@pytest.fixture(scope="module")
def model():
    df = engineer_features(generate_loans(800, seed=0))
    X = df[get_feature_columns(df)].values
    y = df[TARGET_COL].values
    return train_model(X, y, get_feature_columns(df))

SAMPLE = {
    "credit_score": 650, "annual_income": 55000.0, "loan_amount": 12000.0,
    "loan_term": 36, "employment_years": 5.0, "debt_to_income": 0.25,
    "num_open_accounts": 6, "num_derogatory_marks": 1,
    "home_ownership": "RENT", "loan_purpose": "debt_consolidation",
}

def test_score_one_returns_tuple(model):
    prob, tier, factors = score_one(model, SAMPLE)
    assert isinstance(prob, float)
    assert tier in ("Low", "Medium", "High")
    assert isinstance(factors, list) and len(factors) == 3

def test_score_one_probability_valid(model):
    prob, _, _ = score_one(model, SAMPLE)
    assert 0.0 <= prob <= 1.0

def test_score_one_factors_have_direction(model):
    _, _, factors = score_one(model, SAMPLE)
    assert all("direction" in f for f in factors)

def test_score_batch_adds_columns(model):
    df = generate_loans(50, seed=5)
    result = score_batch(model, df)
    assert "default_probability" in result.columns
    assert "risk_tier" in result.columns

def test_score_batch_preserves_row_count(model):
    df = generate_loans(50, seed=5)
    result = score_batch(model, df)
    assert len(result) == 50

def test_score_batch_probabilities_valid(model):
    df = generate_loans(50, seed=5)
    result = score_batch(model, df)
    assert result["default_probability"].between(0, 1).all()
