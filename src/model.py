import joblib
import numpy as np
from dataclasses import dataclass
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier


@dataclass
class ModelResult:
    model: XGBClassifier
    roc_auc: float
    f1: float
    precision: float
    recall: float
    threshold: float
    feature_names: list[str]

    def save(self, path: str) -> None:
        joblib.dump(self, path)


def load_model(path: str) -> ModelResult:
    return joblib.load(path)


def _tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.2, 0.7, 0.05):
        preds = (probs >= t).astype(int)
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return round(float(best_t), 2)


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_splits: int = 5,
) -> ModelResult:
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    roc_auc = roc_auc_score(y, oof_probs)
    threshold = _tune_threshold(y, oof_probs)
    oof_preds = (oof_probs >= threshold).astype(int)

    model.fit(X, y)
    return ModelResult(
        model=model,
        roc_auc=round(roc_auc, 4),
        f1=round(f1_score(y, oof_preds, zero_division=0), 4),
        precision=round(precision_score(y, oof_preds, zero_division=0), 4),
        recall=round(recall_score(y, oof_preds, zero_division=0), 4),
        threshold=threshold,
        feature_names=feature_names,
    )
