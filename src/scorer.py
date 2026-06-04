import numpy as np
import pandas as pd
from .features import engineer_features, get_feature_columns, TARGET_COL
from .model import ModelResult
from .explainer import top_factors

RISK_TIERS = [(0.20, "Low"), (0.50, "Medium"), (1.01, "High")]


def _tier(prob: float) -> str:
    for cutoff, label in RISK_TIERS:
        if prob < cutoff:
            return label
    return "High"


def score_one(result: ModelResult, raw_features: dict) -> tuple[float, str, list[dict]]:
    df = pd.DataFrame([raw_features])
    df = engineer_features(df)
    for col in result.feature_names:
        if col not in df.columns:
            df[col] = 0
    X = df[result.feature_names].values
    prob = float(result.model.predict_proba(X)[0, 1])
    factors = top_factors(result, X[0])
    return round(prob, 4), _tier(prob), factors


def score_batch(result: ModelResult, raw_df: pd.DataFrame) -> pd.DataFrame:
    df_eng = engineer_features(raw_df.copy())
    for col in result.feature_names:
        if col not in df_eng.columns:
            df_eng[col] = 0
    X = df_eng[result.feature_names].values
    probs = result.model.predict_proba(X)[:, 1]
    out = raw_df.copy()
    out["default_probability"] = probs.round(4)
    out["risk_tier"] = [_tier(p) for p in probs]
    return out
