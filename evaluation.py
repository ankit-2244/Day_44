"""
evaluation.py
-------------
Shared metric computation and results persistence for both tasks.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Time-series metrics ────────────────────────────────────────────────────────

def compute_mae(actual: pd.Series, predicted: pd.Series) -> float:
    """
    Mean Absolute Error.

    Business meaning: on average, the forecast is off by this many units
    of revenue.  Easy to explain to a non-technical inventory manager.

    Parameters
    ----------
    actual, predicted : pd.Series

    Returns
    -------
    float
    """
    return float(np.mean(np.abs(actual.values - predicted.values)))


def compute_rmse(actual: pd.Series, predicted: pd.Series) -> float:
    """
    Root Mean Squared Error.

    Penalises large errors more than MAE.  Relevant when very wrong forecasts
    (e.g., a 10× understock) have disproportionate business impact.

    Parameters
    ----------
    actual, predicted : pd.Series

    Returns
    -------
    float
    """
    return float(np.sqrt(np.mean((actual.values - predicted.values) ** 2)))


def compute_mape(actual: pd.Series, predicted: pd.Series,
                 epsilon: float = 1.0) -> float:
    """
    Mean Absolute Percentage Error.

    Normalises the error relative to the actual value — useful for comparing
    accuracy across products/SKUs with different revenue magnitudes.

    ``epsilon`` guards against division by zero on zero-revenue days.

    Parameters
    ----------
    actual, predicted : pd.Series
    epsilon : float
        Small constant added to the denominator.

    Returns
    -------
    float
        MAPE as a fraction (multiply by 100 for percentage).
    """
    return float(np.mean(
        np.abs(actual.values - predicted.values) / (np.abs(actual.values) + epsilon)
    ))


def summarise_ts_metrics(actual: pd.Series, arima_pred: pd.Series,
                          sarima_pred: pd.Series | None = None) -> pd.DataFrame:
    """
    Build a comparison table of time-series evaluation metrics.

    Parameters
    ----------
    actual : pd.Series
        Hold-out actual values.
    arima_pred : pd.Series
        ARIMA forecast.
    sarima_pred : pd.Series | None
        SARIMA forecast (optional).

    Returns
    -------
    pd.DataFrame
        Rows = models, Columns = MAE / RMSE / MAPE.
    """
    rows = [{
        "Model": "ARIMA",
        "MAE":   compute_mae(actual,  arima_pred),
        "RMSE":  compute_rmse(actual, arima_pred),
        "MAPE":  compute_mape(actual, arima_pred) * 100,
    }]

    if sarima_pred is not None:
        rows.append({
            "Model": "SARIMA",
            "MAE":   compute_mae(actual,  sarima_pred),
            "RMSE":  compute_rmse(actual, sarima_pred),
            "MAPE":  compute_mape(actual, sarima_pred) * 100,
        })

    df = pd.DataFrame(rows).set_index("Model")

    print("\n[summarise_ts_metrics] Model Comparison:")
    print(df.to_string(float_format="{:.2f}".format))

    if sarima_pred is not None:
        arima_rmse  = df.loc["ARIMA",  "RMSE"]
        sarima_rmse = df.loc["SARIMA", "RMSE"]
        improvement = (arima_rmse - sarima_rmse) / arima_rmse * 100
        print(f"\n  SARIMA RMSE improvement over ARIMA: {improvement:.1f}%")
        verdict = (
            "✓ Complexity justified — improvement > 5%"
            if improvement > 5
            else "✗ Marginal gain — ARIMA may be preferred for simplicity"
        )
        print(f"  → {verdict}")

    return df


# ── Residual diagnostics ──────────────────────────────────────────────────────

def plot_residuals(actual: pd.Series, predicted: pd.Series,
                   model_name: str = "Model",
                   save_path: str | None = None) -> None:
    """
    Plot residuals over time and their distribution.  Helps spot systematic
    bias or heteroskedasticity in the forecast errors.

    Parameters
    ----------
    actual, predicted : pd.Series
    model_name : str
    save_path : str | None
    """
    residuals = actual.values - predicted.values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(actual.index, residuals, linewidth=0.8, color="steelblue")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_title(f"{model_name} Residuals over Time")
    ax1.set_ylabel("Residual (Actual − Predicted)")
    ax1.grid(True, alpha=0.3)

    ax2.hist(residuals, bins=30, edgecolor="white", color="steelblue", alpha=0.8)
    ax2.set_title(f"{model_name} Residual Distribution")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Frequency")

    plt.suptitle(f"{model_name} — Residual Analysis",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot_residuals] Saved → {save_path}")
    plt.close()


# ── Results persistence ────────────────────────────────────────────────────────

def save_results_json(data: dict, filepath: str) -> None:
    """
    Serialise a results dictionary to JSON.

    Converts numpy scalars / arrays to Python native types for JSON
    compatibility.

    Parameters
    ----------
    data : dict
    filepath : str
    """
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    clean = {k: _convert(v) for k, v in data.items()}
    with open(filepath, "w") as fh:
        json.dump(clean, fh, indent=2)
    print(f"[save_results_json] Saved → {filepath}")


def save_forecast_csv(actual: pd.Series, forecast: pd.Series,
                      filepath: str) -> None:
    """
    Save a comparison of actual vs forecast to CSV for downstream reporting.

    Parameters
    ----------
    actual, forecast : pd.Series
    filepath : str
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "date":     actual.index,
        "actual":   actual.values,
        "forecast": forecast.values,
        "error":    actual.values - forecast.values,
    })
    out.to_csv(filepath, index=False)
    print(f"[save_forecast_csv] Saved → {filepath}")
