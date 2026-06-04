import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .model import ModelResult


def get_shap_values(result: ModelResult, X: np.ndarray) -> np.ndarray:
    explainer = shap.TreeExplainer(result.model)
    return explainer.shap_values(X)


def waterfall_figure(result: ModelResult, X_row: np.ndarray) -> plt.Figure:
    explainer = shap.TreeExplainer(result.model)
    shap_vals = explainer(X_row.reshape(1, -1))
    shap.plots.waterfall(shap_vals[0], show=False)
    fig = plt.gcf()
    plt.tight_layout()
    return fig


def beeswarm_figure(result: ModelResult, X: np.ndarray) -> plt.Figure:
    explainer = shap.TreeExplainer(result.model)
    shap_vals = explainer(X)
    shap.plots.beeswarm(shap_vals, show=False)
    fig = plt.gcf()
    plt.tight_layout()
    return fig


def top_factors(result: ModelResult, X_row: np.ndarray, n: int = 3) -> list[dict]:
    explainer = shap.TreeExplainer(result.model)
    sv = explainer.shap_values(X_row.reshape(1, -1))[0]
    idx = np.argsort(np.abs(sv))[::-1][:n]
    return [
        {
            "feature": result.feature_names[i],
            "shap_value": round(float(sv[i]), 4),
            "direction": "increases risk" if sv[i] > 0 else "decreases risk",
        }
        for i in idx
    ]
