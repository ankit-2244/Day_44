"""
preprocessing.py
----------------
Cleans and validates both datasets before modeling.
Sub-steps 1 & 2:  characterise + fix data quality issues.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


# ── Constants ──────────────────────────────────────────────────────────────────
ADF_SIGNIFICANCE_LEVEL  = 0.05          # α for stationarity test
OUTLIER_IQR_MULTIPLIER  = 3.0           # k in [Q1 − k*IQR, Q3 + k*IQR]
MIN_EXPECTED_INTERVAL   = "1T"          # minimum gap between sensor readings
MAX_EXPECTED_INTERVAL   = "1H"          # flag gaps wider than this
SEASONAL_PERIOD_WEEKLY  = 7             # weekly seasonality (days)
DECOMPOSE_MODEL         = "additive"    # "additive" | "multiplicative"
ROLLING_MEDIAN_WINDOW   = 7             # window for outlier replacement


# ══════════════════════════════════════════════════════════════════════════════
#  E-COMMERCE  (Sub-step 1)
# ══════════════════════════════════════════════════════════════════════════════

def fill_missing_dates_ecommerce(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-index the daily sales series to a continuous date range, filling any
    missing dates with 0 revenue.

    Business rationale: days with no transactions are true zeros (no sales
    occurred), not missing observations.  Leaving gaps would break ARIMA/
    SARIMA which assume a regular time grid.

    Parameters
    ----------
    df : pd.DataFrame
        Date-indexed daily revenue DataFrame (from load_ecommerce).

    Returns
    -------
    pd.DataFrame
        Gap-free daily revenue DataFrame.
    """
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="D")
    n_missing  = len(full_range) - len(df)
    df_filled  = df.reindex(full_range, fill_value=0.0)
    print(f"[fill_missing_dates] Filled {n_missing} missing date(s) with 0.")
    return df_filled


def cap_outliers_iqr(series: pd.Series, k: float = OUTLIER_IQR_MULTIPLIER) -> pd.Series:
    """
    Replace values outside [Q1 − k*IQR, Q3 + k*IQR] with the rolling median
    of the surrounding ``ROLLING_MEDIAN_WINDOW`` observations.

    Business rationale: extreme one-off sales spikes (flash sales, data
    entry errors) distort ARIMA parameter estimates.  A rolling-median
    replacement preserves the local trend better than simple clipping.

    Parameters
    ----------
    series : pd.Series
        Numeric time series.
    k : float
        IQR multiplier for the fence.

    Returns
    -------
    pd.Series
        Outlier-corrected series.
    """
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR    = Q3 - Q1
    lower, upper = Q1 - k * IQR, Q3 + k * IQR
    outlier_mask = (series < lower) | (series > upper)
    n_outliers   = outlier_mask.sum()

    if n_outliers > 0:
        rolling_med = series.rolling(ROLLING_MEDIAN_WINDOW, min_periods=1, center=True).median()
        series = series.where(~outlier_mask, rolling_med)
        print(f"[cap_outliers_iqr] Replaced {n_outliers} outlier(s). "
              f"Fence: [{lower:.1f}, {upper:.1f}]")
    else:
        print("[cap_outliers_iqr] No outliers detected.")

    return series


def run_adf_test(series: pd.Series, label: str = "series") -> dict:
    """
    Augmented Dickey–Fuller test for stationarity.

    H₀: The series has a unit root (non-stationary).
    Reject H₀ when p-value < ADF_SIGNIFICANCE_LEVEL.

    Parameters
    ----------
    series : pd.Series
        Numeric time series.
    label : str
        Human-readable name for print output.

    Returns
    -------
    dict
        Keys: 'statistic', 'p_value', 'critical_values', 'is_stationary'.
    """
    result = adfuller(series.dropna(), autolag="AIC")
    is_stationary = result[1] < ADF_SIGNIFICANCE_LEVEL

    output = {
        "statistic":       result[0],
        "p_value":         result[1],
        "critical_values": result[4],
        "is_stationary":   is_stationary,
    }

    print(f"\n[ADF Test — {label}]")
    print(f"  Statistic  : {result[0]:.4f}")
    print(f"  p-value    : {result[1]:.4f}")
    for cv_label, cv_val in result[4].items():
        print(f"  Critical ({cv_label}): {cv_val:.4f}")
    print(f"  → {'STATIONARY ✓' if is_stationary else 'NON-STATIONARY ✗'} "
          f"(α = {ADF_SIGNIFICANCE_LEVEL})")

    return output


def plot_decomposition(series: pd.Series, period: int = SEASONAL_PERIOD_WEEKLY,
                       save_path: str | None = None) -> None:
    """
    Plot and optionally save the STL/classical decomposition of a time series
    (trend + seasonality + residual).

    Parameters
    ----------
    series : pd.Series
        Date-indexed daily sales series.
    period : int
        Seasonality period in time steps.
    save_path : str | None
        If provided, save figure to this path instead of displaying.
    """
    decomp = seasonal_decompose(series, model=DECOMPOSE_MODEL, period=period,
                                extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    components = {
        "Observed":   series,
        "Trend":      decomp.trend,
        "Seasonal":   decomp.seasonal,
        "Residual":   decomp.resid,
    }

    for ax, (title, data) in zip(axes, components.items()):
        ax.plot(data, linewidth=0.8)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Time Series Decomposition — Daily E-Commerce Revenue",
                      fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot_decomposition] Saved → {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  SENSOR DATA  (Sub-step 2)
# ══════════════════════════════════════════════════════════════════════════════

def audit_sensor_quality(df: pd.DataFrame) -> dict:
    """
    Produce a quality report for the raw sensor DataFrame.

    Checks:
    1. Null counts per column.
    2. Duplicate timestamps.
    3. Irregular sampling intervals.
    4. Class balance of the target variable.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sensor DataFrame with a 'timestamp' column.

    Returns
    -------
    dict
        Quality report with keys: 'null_counts', 'duplicate_timestamps',
        'interval_stats', 'class_balance'.
    """
    report: dict = {}

    # 1. Nulls
    report["null_counts"] = df.isnull().sum().to_dict()
    n_null = sum(v for v in report["null_counts"].values())
    print(f"[audit_sensor_quality] Total null cells: {n_null}")

    # 2. Duplicate timestamps
    dupes = df["timestamp"].duplicated().sum()
    report["duplicate_timestamps"] = int(dupes)
    print(f"[audit_sensor_quality] Duplicate timestamps: {dupes}")

    # 3. Sampling intervals
    intervals = df["timestamp"].diff().dropna()
    report["interval_stats"] = {
        "min":    str(intervals.min()),
        "max":    str(intervals.max()),
        "median": str(intervals.median()),
        "mode":   str(intervals.mode().iloc[0]) if not intervals.mode().empty else "N/A",
    }
    print(f"[audit_sensor_quality] Interval — "
          f"min={report['interval_stats']['min']}, "
          f"max={report['interval_stats']['max']}, "
          f"median={report['interval_stats']['median']}")

    # 4. Target balance
    if "machine_status" in df.columns:
        vc = df["machine_status"].value_counts(normalize=True).to_dict()
        report["class_balance"] = vc
        print(f"[audit_sensor_quality] Target distribution: {vc}")

    return report


def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all data-quality fixes identified in ``audit_sensor_quality``.

    Fixes applied (with rationale):
    ① Remove duplicate timestamps — duplicates cause double-counting of
      readings and break window-based feature engineering.
    ② Drop rows where 'timestamp' is NaT — unparseable dates cannot be
      placed on the timeline; we cannot impute a position.
    ③ Forward-fill missing sensor readings — for physical sensor signals,
      a short gap most likely means the last known value persists until the
      next valid reading (hold-last-known-good).
    ④ Re-sort and reset index — ensures monotonic time order required by
      lag/rolling operations.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sensor DataFrame (output of load_sensor).

    Returns
    -------
    pd.DataFrame
        Cleaned sensor DataFrame.
    """
    original_len = len(df)

    # ① Drop duplicate timestamps (keep first)
    df = df.drop_duplicates(subset="timestamp", keep="first")
    print(f"[clean_sensor_data] Removed {original_len - len(df)} duplicate rows.")

    # ② Drop NaT timestamps
    n_nat = df["timestamp"].isna().sum()
    df = df.dropna(subset=["timestamp"])
    print(f"[clean_sensor_data] Dropped {n_nat} NaT timestamp row(s).")

    # ③ Sort by time, then forward-fill
    df = df.sort_values("timestamp").reset_index(drop=True)
    sensor_cols = [c for c in df.columns if c not in ("timestamp", "machine_status")]
    n_filled    = df[sensor_cols].isna().sum().sum()
    df[sensor_cols] = df[sensor_cols].ffill().bfill()
    print(f"[clean_sensor_data] Forward/backward-filled {n_filled} missing sensor value(s).")

    # ④ Encode target if string
    if "machine_status" in df.columns:
        df = _encode_machine_status(df)

    print(f"[clean_sensor_data] Final shape: {df.shape}")
    return df


def _encode_machine_status(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce the machine_status column to binary int (0 = NORMAL, 1 = BROKEN/
    RECOVERING).

    The Pump Sensor dataset uses string labels; models need numeric targets.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    if df["machine_status"].dtype == object:
        mapping = {"NORMAL": 0, "BROKEN": 1, "RECOVERING": 1}
        df["machine_status"] = df["machine_status"].map(mapping).fillna(0).astype(int)
        print("[_encode_machine_status] Encoded string labels → {0: NORMAL, 1: BROKEN/RECOVERING}")
    return df


def detect_sensor_outliers(df: pd.DataFrame, z_thresh: float = 4.0) -> pd.DataFrame:
    """
    Cap extreme sensor readings using a per-column z-score threshold.

    Physical sensor spikes beyond ±``z_thresh`` standard deviations are
    almost certainly measurement artefacts.  Capping (not dropping) preserves
    row count for sequence models.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned sensor DataFrame.
    z_thresh : float
        Z-score threshold for capping.

    Returns
    -------
    pd.DataFrame
        DataFrame with outlier sensor values capped.
    """
    sensor_cols  = [c for c in df.columns if c not in ("timestamp", "machine_status")]
    total_capped = 0

    for col in sensor_cols:
        col_mean = df[col].mean()
        col_std  = df[col].std()
        if col_std == 0:
            continue
        lower = col_mean - z_thresh * col_std
        upper = col_mean + z_thresh * col_std
        n_below = (df[col] < lower).sum()
        n_above = (df[col] > upper).sum()
        df[col] = df[col].clip(lower, upper)
        total_capped += n_below + n_above

    print(f"[detect_sensor_outliers] Capped {total_capped} extreme reading(s) "
          f"(|z| > {z_thresh}).")
    return df
