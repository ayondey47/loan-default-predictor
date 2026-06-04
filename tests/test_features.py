import pandas as pd
import numpy as np
import pytest
from src.generator import generate_loans
from src.features import engineer_features, get_feature_columns, TARGET_COL

@pytest.fixture
def raw_df():
    return generate_loans(200, seed=7)

def test_returns_dataframe(raw_df):
    result = engineer_features(raw_df)
    assert isinstance(result, pd.DataFrame)

def test_no_nans(raw_df):
    result = engineer_features(raw_df)
    assert result.isnull().sum().sum() == 0

def test_categoricals_encoded(raw_df):
    result = engineer_features(raw_df)
    assert "home_ownership" not in result.columns
    assert "loan_purpose" not in result.columns
    assert any(c.startswith("home_ownership_") for c in result.columns)

def test_loan_to_income_added(raw_df):
    result = engineer_features(raw_df)
    assert "loan_to_income" in result.columns

def test_loan_to_income_clipped(raw_df):
    result = engineer_features(raw_df)
    assert result["loan_to_income"].max() <= 5.0

def test_get_feature_columns_excludes_target(raw_df):
    result = engineer_features(raw_df)
    cols = get_feature_columns(result)
    assert TARGET_COL not in cols
    assert len(cols) > 0

def test_original_not_modified(raw_df):
    original_cols = list(raw_df.columns)
    engineer_features(raw_df)
    assert list(raw_df.columns) == original_cols
