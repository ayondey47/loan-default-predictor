import pytest
import numpy as np
from src.generator import generate_loans
from src.features import engineer_features, get_feature_columns, TARGET_COL
from src.model import train_model, ModelResult, load_model
import tempfile, os

@pytest.fixture(scope="module")
def trained():
    df = engineer_features(generate_loans(800, seed=0))
    X = df[get_feature_columns(df)].values
    y = df[TARGET_COL].values
    return train_model(X, y, get_feature_columns(df))

def test_returns_model_result(trained):
    assert isinstance(trained, ModelResult)

def test_auc_above_chance(trained):
    assert trained.roc_auc > 0.55

def test_probabilities_valid(trained):
    df = engineer_features(generate_loans(100, seed=99))
    X = df[get_feature_columns(df)].values
    probs = trained.model.predict_proba(X)[:, 1]
    assert np.all(probs >= 0) and np.all(probs <= 1)

def test_threshold_between_0_and_1(trained):
    assert 0 < trained.threshold < 1

def test_feature_names_stored(trained):
    assert len(trained.feature_names) > 0

def test_save_and_load(trained, tmp_path):
    path = str(tmp_path / "model.pkl")
    trained.save(path)
    loaded = load_model(path)
    assert isinstance(loaded, ModelResult)
    assert loaded.roc_auc == trained.roc_auc
