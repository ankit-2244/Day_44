"""
sensor_model.py
---------------
Feature engineering and classification model for equipment failure prediction.
Sub-steps 5, 6, 7:  failure prediction, rule-vs-model, cost optimisation.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")


# ── Constants ──────────────────────────────────────────────────────────────────
PREDICTION_HORIZON_HOURS = 24            # predict failure in next 24 h
ROLLING_WINDOWS          = [6, 12, 24]   # hours for rolling statistics
LAG_STEPS                = [1, 6, 12]    # lag feature steps

# Cost matrix (Sub-step 6 & 7)
COST_MISSED_FAILURE      = 10_000   # ₹ emergency repair + production loss
COST_FALSE_ALARM         = 500      # ₹ unnecessary inspection

N_SENSORS_FLEET          = 100_000  # Sub-step 7 fleet size

# Model hyperparameters
RF_N_ESTIMATORS  = 200
RF_MAX_DEPTH     = 8
RF_RANDOM_STATE  = 42


# ── Feature engineering (Sub-step 5) ──────────────────────────────────────────

def create_failure_label(df: pd.DataFrame,
                         horizon_hours: int = PREDICTION_HORIZON_HOURS) -> pd.DataFrame:
    """
    Create the binary prediction target: *will a failure occur in the next
    ``horizon_hours`` hours?*

    Logic: a row is labelled 1 if any row within the next ``horizon_hours``
    rows (proxy for hours given ~1-min intervals) has machine_status == 1.

    Business rationale: the maintenance team needs early warning to despatch
    a technician before the failure event, not a real-time alarm.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned sensor DataFrame with 'machine_status' column.
    horizon_hours : int
        Look-ahead window in hours.

    Returns
    -------
    pd.DataFrame
        DataFrame with new column 'failure_in_horizon'.
    """
    # Estimate rows per hour from median interval
    intervals = df["timestamp"].diff().dropna()
    median_interval_seconds = intervals.median().total_seconds()
    rows_per_hour = max(1, int(3600 / median_interval_seconds))
    horizon_rows  = horizon_hours * rows_per_hour

    df = df.copy()
    df["failure_in_horizon"] = (
        df["machine_status"]
          .rolling(window=horizon_rows, min_periods=1)
          .max()
          .shift(-horizon_rows)
          .fillna(0)
          .astype(int)
    )

    n_positive = df["failure_in_horizon"].sum()
    print(f"[create_failure_label] horizon_rows={horizon_rows} | "
          f"Failure labels: {n_positive} ({100*n_positive/len(df):.2f} %)")
    return df


def engineer_sensor_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build rolling-statistics and lag features from raw sensor columns.

    Features created per sensor signal:
    - Rolling mean   (windows: 6 h, 12 h, 24 h)
    - Rolling std    (same windows)
    - Lag values     (lags: 1, 6, 12 steps)

    Rationale: raw point-in-time readings are noisy.  Rolling aggregates
    capture trend and volatility; lags capture autocorrelation. Together they
    give the classifier a temporal context window.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned sensor DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with original columns plus engineered features.
        Rows with NaN from initial windows are dropped.
    """
    sensor_cols = [c for c in df.columns
                   if c not in ("timestamp", "machine_status", "failure_in_horizon")]

    df = df.copy()
    for col in sensor_cols:
        for w in ROLLING_WINDOWS:
            df[f"{col}_roll_mean_{w}h"] = df[col].rolling(w, min_periods=1).mean()
            df[f"{col}_roll_std_{w}h"]  = df[col].rolling(w, min_periods=1).std().fillna(0)
        for lag in LAG_STEPS:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    before = len(df)
    df = df.dropna()
    print(f"[engineer_sensor_features] Added rolling+lag features. "
          f"Dropped {before - len(df)} NaN rows. Final shape: {df.shape}")
    return df


# ── Train / test split (temporal) ─────────────────────────────────────────────

def sensor_temporal_split(df: pd.DataFrame,
                           train_ratio: float = 0.80
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological 80/20 split for sensor data.

    Parameters
    ----------
    df : pd.DataFrame
    train_ratio : float

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)
    """
    split_idx = int(len(df) * train_ratio)
    train_df  = df.iloc[:split_idx].copy()
    test_df   = df.iloc[split_idx:].copy()
    print(f"[sensor_temporal_split] Train: {len(train_df)}  |  Test: {len(test_df)}")
    return train_df, test_df


# ── Model training (Sub-step 5) ───────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X from target y.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y)
    """
    drop_cols = {"timestamp", "machine_status", "failure_in_horizon"}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df["failure_in_horizon"]
    return X, y


def train_failure_classifier(X_train: pd.DataFrame,
                              y_train: pd.Series) -> Pipeline:
    """
    Train a Random Forest classifier with class-weight balancing to account
    for the severe class imbalance (failures are rare).

    Random Forest is chosen because:
    - Handles non-linear interactions between sensor signals naturally.
    - Provides feature importance for maintenance team explainability.
    - Robust to correlated features (multiple sensors often move together).
    - class_weight='balanced' automatically up-weights minority class.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted pipeline (StandardScaler → RandomForestClassifier).
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            class_weight="balanced",
            random_state=RF_RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)
    print(f"[train_failure_classifier] RF trained on {len(X_train)} samples.")
    return pipeline


def get_feature_importance(pipeline: Pipeline,
                            feature_names: list[str],
                            top_n: int = 15,
                            save_path: str | None = None) -> pd.DataFrame:
    """
    Extract and plot the top-N feature importances from the trained classifier.

    Helps maintenance engineers understand which sensors drive predictions —
    critical for buy-in and debugging.

    Parameters
    ----------
    pipeline : Pipeline
    feature_names : list[str]
    top_n : int
    save_path : str | None

    Returns
    -------
    pd.DataFrame
        Ranked feature importance table.
    """
    clf = pipeline.named_steps["clf"]
    importances = pd.Series(clf.feature_importances_, index=feature_names)
    top = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} Feature Importances — Failure Prediction", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[get_feature_importance] Saved → {save_path}")
    plt.close()

    return importances.nlargest(top_n).reset_index().rename(
        columns={"index": "feature", 0: "importance"}
    )


# ── Evaluation (Sub-step 5) ───────────────────────────────────────────────────

def evaluate_classifier(pipeline: Pipeline,
                         X_test: pd.DataFrame,
                         y_test: pd.Series,
                         threshold: float = 0.5) -> dict:
    """
    Evaluate the classifier at a given decision threshold.

    Metrics reported:
    - Precision / Recall / F1 (threshold-dependent)
    - ROC-AUC (threshold-independent)
    - Confusion matrix

    Business framing: *Recall* matters most — it captures how many actual
    failures we catch.  A missed failure (False Negative) costs far more than
    a false alarm (False Positive).

    Parameters
    ----------
    pipeline : Pipeline
    X_test : pd.DataFrame
    y_test : pd.Series
    threshold : float
        Decision threshold.  Default 0.5; adjust via cost optimisation.

    Returns
    -------
    dict
        Evaluation metrics.
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    roc_auc = roc_auc_score(y_test, y_proba)

    results = {
        "threshold": threshold,
        "roc_auc":   roc_auc,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "recall":    tp / (tp + fn) if (tp + fn) > 0 else 0,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
        "f1":        2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
    }

    print(f"\n[evaluate_classifier] @ threshold={threshold:.2f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  Recall   : {results['recall']:.4f}  ← most important (missed failures)")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  F1       : {results['f1']:.4f}")
    print(f"  Confusion : TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    return results


# ── Rule vs Model (Sub-step 6) ────────────────────────────────────────────────

def evaluate_threshold_rule(df_test: pd.DataFrame,
                             signal_col: str,
                             threshold_value: float) -> dict:
    """
    Evaluate a simple 'signal > threshold' rule as a failure detector.

    This is the benchmark a domain expert would propose ("if sensor_XX
    exceeds Y, flag it").  We compare it to the ML model on the same cost
    matrix to make an objective deployment recommendation.

    Parameters
    ----------
    df_test : pd.DataFrame
        Test set with 'failure_in_horizon' column.
    signal_col : str
        Sensor column to threshold.
    threshold_value : float
        Threshold value (e.g., 95th percentile during non-failure periods).

    Returns
    -------
    dict
        Same keys as evaluate_classifier.
    """
    if signal_col not in df_test.columns:
        raise ValueError(f"Signal column '{signal_col}' not found in test DataFrame.")

    y_pred = (df_test[signal_col] > threshold_value).astype(int)
    y_true = df_test["failure_in_horizon"]

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    results = {
        "rule":       f"{signal_col} > {threshold_value:.2f}",
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "recall":     tp / (tp + fn) if (tp + fn) > 0 else 0,
        "precision":  tp / (tp + fp) if (tp + fp) > 0 else 0,
        "f1":         2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
    }

    print(f"\n[evaluate_threshold_rule] Rule: {results['rule']}")
    print(f"  Recall   : {results['recall']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  F1       : {results['f1']:.4f}")
    print(f"  Confusion: TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    return results


def compute_cost(tp: int, fp: int, fn: int, tn: int,
                 cost_miss: float = COST_MISSED_FAILURE,
                 cost_alarm: float = COST_FALSE_ALARM) -> float:
    """
    Compute total business cost from a confusion matrix.

    Cost model:
    - Each FN (missed failure)  → COST_MISSED_FAILURE
    - Each FP (false alarm)     → COST_FALSE_ALARM
    - TP and TN have no cost    (ideal outcomes)

    Parameters
    ----------
    tp, fp, fn, tn : int
        Confusion matrix entries.
    cost_miss : float
        Cost of a missed failure (₹).
    cost_alarm : float
        Cost of a false alarm (₹).

    Returns
    -------
    float
        Total cost in ₹.
    """
    return fn * cost_miss + fp * cost_alarm


# ── Fleet-scale cost optimisation (Sub-step 7) ────────────────────────────────

def find_cost_optimal_threshold(pipeline: Pipeline,
                                 X_test: pd.DataFrame,
                                 y_test: pd.Series,
                                 cost_miss: float = COST_MISSED_FAILURE,
                                 cost_alarm: float = COST_FALSE_ALARM,
                                 save_path: str | None = None) -> dict:
    """
    Sweep decision thresholds from 0.01 to 0.99 and find the one that
    minimises total business cost per sensor per day.

    Scale to fleet: multiply per-sensor cost by N_SENSORS_FLEET.

    The cost-optimal threshold often differs from the F1-optimal threshold
    because F1 treats FP and FN symmetrically, while in practice FN costs
    20× more than FP.

    Parameters
    ----------
    pipeline : Pipeline
    X_test : pd.DataFrame
    y_test : pd.Series
    cost_miss, cost_alarm : float
    save_path : str | None

    Returns
    -------
    dict
        Keys: 'cost_optimal_threshold', 'f1_optimal_threshold',
              'min_cost_per_sensor', 'expected_daily_fleet_cost'.
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 99)

    costs, f1s = [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn_v, fp_v, fn_v, tp_v = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        total_cost = fn_v * cost_miss + fp_v * cost_alarm
        costs.append(total_cost)

        denom = 2 * tp_v + fp_v + fn_v
        f1s.append(2 * tp_v / denom if denom > 0 else 0)

    costs = np.array(costs)
    f1s   = np.array(f1s)

    cost_opt_idx = np.argmin(costs)
    f1_opt_idx   = np.argmax(f1s)

    cost_opt_threshold = thresholds[cost_opt_idx]
    f1_opt_threshold   = thresholds[f1_opt_idx]
    min_cost_per_sensor = costs[cost_opt_idx] / len(y_test)

    # Fleet daily cost
    # n_readings_per_day = rows per sensor per day
    n_rows = len(y_test)
    fleet_daily_cost = (costs[cost_opt_idx] / n_rows) * N_SENSORS_FLEET

    print(f"\n[find_cost_optimal_threshold]")
    print(f"  Cost-optimal threshold : {cost_opt_threshold:.2f}")
    print(f"  F1-optimal  threshold  : {f1_opt_threshold:.2f}")
    print(f"  Min cost / sensor      : ₹ {min_cost_per_sensor:,.2f}")
    print(f"  Expected daily fleet cost ({N_SENSORS_FLEET:,} sensors): "
          f"₹ {fleet_daily_cost:,.0f}")

    # Plot cost vs threshold
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(thresholds, costs / n_rows, color="crimson", label="Cost per sensor (₹)")
    ax1.axvline(cost_opt_threshold, color="crimson", linestyle="--",
                label=f"Cost-optimal = {cost_opt_threshold:.2f}")
    ax1.set_xlabel("Decision Threshold")
    ax1.set_ylabel("Cost per Sensor (₹)", color="crimson")

    ax2 = ax1.twinx()
    ax2.plot(thresholds, f1s, color="steelblue", label="F1 Score")
    ax2.axvline(f1_opt_threshold, color="steelblue", linestyle="--",
                label=f"F1-optimal = {f1_opt_threshold:.2f}")
    ax2.set_ylabel("F1 Score", color="steelblue")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.set_title("Cost vs F1 by Decision Threshold — Fleet Scale", fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[find_cost_optimal_threshold] Saved → {save_path}")
    plt.close()

    return {
        "cost_optimal_threshold":    cost_opt_threshold,
        "f1_optimal_threshold":      f1_opt_threshold,
        "min_cost_per_sensor":       min_cost_per_sensor,
        "expected_daily_fleet_cost": fleet_daily_cost,
    }
