"""
ts_modeling.py
--------------
Time-series model building and forecasting for e-commerce sales.
Sub-steps 3 & 4:  ARIMA baseline  →  SARIMA improved model.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from itertools import product

warnings.filterwarnings("ignore")


# ── Constants ──────────────────────────────────────────────────────────────────
TRAIN_RATIO      = 0.70   # 70 % of observations → training
VALID_RATIO      = 0.15   # 15 % → validation (used during grid search)
# remaining 15 % → final hold-out test

# ARIMA search space (kept small to run in reasonable time)
AR_RANGE     = range(0, 4)     # p
DIFF_RANGE   = range(0, 2)     # d
MA_RANGE     = range(0, 4)     # q

# SARIMA seasonal order (weekly seasonality s = 7)
SEASONAL_S   = 7
SAR_RANGE    = range(0, 2)     # P
SDIFF_RANGE  = range(0, 2)     # D
SMA_RANGE    = range(0, 2)     # Q

FORECAST_HORIZON = 30          # days to forecast on the hold-out set


# ── Time-aware split ───────────────────────────────────────────────────────────

def time_based_split(df: pd.DataFrame,
                     train_ratio: float = TRAIN_RATIO,
                     valid_ratio: float = VALID_RATIO
                     ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Split a date-indexed DataFrame into train / validation / test using
    a strict temporal cut-off.

    ⚠️  Random splits are NEVER used on time-series data — they leak
    future information into training and produce falsely optimistic metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Daily revenue DataFrame (output of preprocessing).
    train_ratio : float
        Fraction of rows for training.
    valid_ratio : float
        Fraction of rows for validation.

    Returns
    -------
    tuple[pd.Series, pd.Series, pd.Series]
        (train, validation, test) — each a pd.Series named 'daily_revenue'.
    """
    n       = len(df)
    i_train = int(n * train_ratio)
    i_valid = int(n * (train_ratio + valid_ratio))

    series  = df["daily_revenue"]
    train   = series.iloc[:i_train]
    valid   = series.iloc[i_train:i_valid]
    test    = series.iloc[i_valid:]

    print(
        f"[time_based_split] "
        f"Train: {len(train)} ({train.index.min().date()}→{train.index.max().date()}) | "
        f"Valid: {len(valid)} ({valid.index.min().date()}→{valid.index.max().date()}) | "
        f"Test : {len(test)}  ({test.index.min().date()}→{test.index.max().date()})"
    )
    return train, valid, test


# ── ARIMA baseline (Sub-step 3) ────────────────────────────────────────────────

def select_arima_order(train: pd.Series,
                       valid: pd.Series,
                       p_range: range = AR_RANGE,
                       d_range: range = DIFF_RANGE,
                       q_range: range = MA_RANGE) -> tuple[int, int, int]:
    """
    Grid-search over (p, d, q) to minimise validation RMSE.

    Fitting every combination is O(|p|×|d|×|q|) and can be slow; a production
    system would use pmdarima.auto_arima.  For teaching purposes the brute-
    force approach is explicit about the search procedure.

    Parameters
    ----------
    train : pd.Series
        Training split.
    valid : pd.Series
        Validation split (used only for metric calculation — not for fitting).
    p_range, d_range, q_range : range
        Search grids for AR, differencing, and MA orders respectively.

    Returns
    -------
    tuple[int, int, int]
        Best (p, d, q) order.
    """
    best_order = (1, 1, 1)
    best_rmse  = np.inf

    for p, d, q in product(p_range, d_range, q_range):
        try:
            model = ARIMA(train, order=(p, d, q)).fit()
            n_valid = len(valid)
            forecast = model.forecast(steps=n_valid)
            rmse = np.sqrt(np.mean((valid.values - forecast.values) ** 2))
            if rmse < best_rmse:
                best_rmse  = rmse
                best_order = (p, d, q)
        except Exception:
            continue   # some (p,d,q) combos are non-invertible — skip silently

    print(f"[select_arima_order] Best ARIMA{best_order}  →  Validation RMSE = {best_rmse:.2f}")
    return best_order


def fit_arima(train: pd.Series, order: tuple[int, int, int]) -> ARIMA:
    """
    Fit an ARIMA model on the training series.

    Parameters
    ----------
    train : pd.Series
        Training data.
    order : tuple[int, int, int]
        (p, d, q) order.

    Returns
    -------
    Fitted ARIMA results object.
    """
    try:
        model = ARIMA(train, order=order).fit()
        print(f"[fit_arima] ARIMA{order} fitted.  AIC = {model.aic:.2f}")
        return model
    except Exception as e:
        raise RuntimeError(f"ARIMA fitting failed for order {order}: {e}") from e


# ── SARIMA improved model (Sub-step 4) ────────────────────────────────────────

def select_sarima_order(train: pd.Series,
                        valid: pd.Series,
                        arima_order: tuple[int, int, int],
                        seasonal_s: int = SEASONAL_S) -> tuple[int, int, int, int]:
    """
    Grid-search over (P, D, Q) seasonal orders for a fixed ARIMA(p,d,q) core.

    Fixing the non-seasonal order avoids an explosion in search complexity
    while still allowing seasonal components to improve the fit.

    Parameters
    ----------
    train : pd.Series
        Training split.
    valid : pd.Series
        Validation split.
    arima_order : tuple[int, int, int]
        Non-seasonal (p, d, q) from ``select_arima_order``.
    seasonal_s : int
        Periodicity (7 = weekly).

    Returns
    -------
    tuple[int, int, int, int]
        Best (P, D, Q, s) seasonal order.
    """
    best_seasonal = (1, 1, 1, seasonal_s)
    best_rmse     = np.inf

    for P, D, Q in product(SAR_RANGE, SDIFF_RANGE, SMA_RANGE):
        try:
            model = SARIMAX(
                train,
                order=arima_order,
                seasonal_order=(P, D, Q, seasonal_s),
            ).fit(disp=False)
            forecast = model.forecast(steps=len(valid))
            rmse = np.sqrt(np.mean((valid.values - forecast.values) ** 2))
            if rmse < best_rmse:
                best_rmse     = rmse
                best_seasonal = (P, D, Q, seasonal_s)
        except Exception:
            continue

    print(f"[select_sarima_order] Best seasonal order: {best_seasonal}  "
          f"→  Validation RMSE = {best_rmse:.2f}")
    return best_seasonal


def fit_sarima(train: pd.Series,
               arima_order: tuple[int, int, int],
               seasonal_order: tuple[int, int, int, int]) -> SARIMAX:
    """
    Fit a SARIMA model.

    Parameters
    ----------
    train : pd.Series
    arima_order : tuple[int, int, int]
    seasonal_order : tuple[int, int, int, int]

    Returns
    -------
    Fitted SARIMAX results object.
    """
    try:
        model = SARIMAX(
            train,
            order=arima_order,
            seasonal_order=seasonal_order,
        ).fit(disp=False)
        print(f"[fit_sarima] SARIMA{arima_order}×{seasonal_order} fitted.  AIC = {model.aic:.2f}")
        return model
    except Exception as e:
        raise RuntimeError(f"SARIMA fitting failed: {e}") from e


# ── Forecasting & plotting ─────────────────────────────────────────────────────

def generate_forecast(model, horizon: int, last_train_index: pd.DatetimeIndex
                      ) -> pd.Series:
    """
    Generate an *h*-step-ahead forecast from a fitted statsmodels model.

    Parameters
    ----------
    model : fitted ARIMA or SARIMAX result
    horizon : int
        Number of days to forecast.
    last_train_index : pd.DatetimeIndex
        Used to build a forward-looking DatetimeIndex for the forecast.

    Returns
    -------
    pd.Series
        Forecast values with a DatetimeIndex.
    """
    forecast_vals = model.forecast(steps=horizon)
    forecast_idx  = pd.date_range(
        start=last_train_index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )
    return pd.Series(forecast_vals.values, index=forecast_idx, name="forecast")


def plot_forecast(train: pd.Series, test: pd.Series,
                  arima_forecast: pd.Series, sarima_forecast: pd.Series | None = None,
                  save_path: str | None = None) -> None:
    """
    Plot actual vs. forecasted daily revenue for model comparison.

    Parameters
    ----------
    train, test : pd.Series
        Training and hold-out actual values.
    arima_forecast, sarima_forecast : pd.Series
        Forecast series from ARIMA and (optionally) SARIMA.
    save_path : str | None
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    # Show only the last 60 days of train for readability
    ax.plot(train.iloc[-60:], label="Actual (Train)", color="steelblue", linewidth=1)
    ax.plot(test,             label="Actual (Test)",  color="black",     linewidth=1.2)
    ax.plot(arima_forecast,   label="ARIMA Forecast", color="tomato",    linestyle="--")

    if sarima_forecast is not None:
        ax.plot(sarima_forecast, label="SARIMA Forecast", color="seagreen", linestyle="--")

    ax.set_title("Sales Forecast vs Actual — ARIMA vs SARIMA", fontsize=13, fontweight="bold")
    ax.set_ylabel("Daily Revenue")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot_forecast] Saved → {save_path}")
    plt.close()


def plot_acf_pacf(series: pd.Series, lags: int = 40,
                  save_path: str | None = None) -> None:
    """
    Plot ACF and PACF side-by-side to guide ARIMA order selection.

    - ACF: identifies MA order (q) — the lag at which correlation drops off.
    - PACF: identifies AR order (p) — the lag at which partial correlation
      drops off.

    Parameters
    ----------
    series : pd.Series
    lags : int
    save_path : str | None
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf( series.dropna(), lags=lags, ax=ax1, title="ACF — Daily Revenue")
    plot_pacf(series.dropna(), lags=lags, ax=ax2, title="PACF — Daily Revenue")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot_acf_pacf] Saved → {save_path}")
    plt.close()
