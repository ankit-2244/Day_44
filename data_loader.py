"""
data_loader.py
--------------
Handles loading and initial validation of raw datasets.
Sub-steps 1 & 2 depend on these functions.
"""

import os
import pandas as pd
from pathlib import Path


# ── Constants ──────────────────────────────────────────────────────────────────
ECOMMERCE_FILENAME = "ecommerce_sales_ts.csv"
SENSOR_FILENAME    = "sensor_data.csv"

DATE_COLUMN_ECOMM  = "order_purchase_timestamp"   # adjust if header differs
SALES_COLUMN       = "revenue"                     # adjust if header differs
SENSOR_DATE_COL    = "timestamp"
SENSOR_TARGET_COL  = "machine_status"              # 0 = normal, 1 = failure


# ── Helpers ────────────────────────────────────────────────────────────────────

def _resolve_data_path(filename: str) -> Path:
    """
    Locate *filename* by searching the current working directory and its
    parents up to 3 levels.  Raises FileNotFoundError with a helpful message
    if the file cannot be found — avoids hardcoded absolute paths.

    Parameters
    ----------
    filename : str
        Name of the CSV file to locate.

    Returns
    -------
    Path
        Resolved absolute path to the file.
    """
    # 1. Exact match from cwd
    cwd = Path.cwd()
    for depth in range(4):
        candidate = cwd.joinpath(*[".."] * depth) / filename
        if candidate.resolve().exists():
            return candidate.resolve()

    # 2. Same directory as this script
    script_dir = Path(__file__).parent
    for depth in range(4):
        candidate = script_dir.joinpath(*[".."] * depth) / filename
        if candidate.resolve().exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Cannot locate '{filename}'.\n"
        f"Place the file in the project root or the working directory "
        f"before running.\nSearched from: {cwd}"
    )


def _validate_dataframe(df: pd.DataFrame, required_cols: list[str], name: str) -> None:
    """
    Assert that *df* contains all *required_cols*.  Raises ValueError with a
    clear message if any column is missing — defensive guard for downstream
    processing.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    required_cols : list[str]
        Columns that must be present.
    name : str
        Dataset label used in the error message.
    """
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        available = df.columns.tolist()
        raise ValueError(
            f"[{name}] Missing required column(s): {missing}.\n"
            f"Available columns: {available}"
        )


# ── Public loaders ─────────────────────────────────────────────────────────────

def load_ecommerce(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the e-commerce sales time-series CSV.

    The function:
    1. Locates the file (auto-search if *filepath* is None).
    2. Parses the date column and sets it as the index.
    3. Aggregates to daily frequency (sum of revenue).
    4. Returns a tidy, date-indexed DataFrame.

    Parameters
    ----------
    filepath : str | None
        Explicit path to the CSV file.  If None, the file is discovered
        automatically via ``_resolve_data_path``.

    Returns
    -------
    pd.DataFrame
        Columns: ['daily_revenue']; DatetimeIndex at daily ('D') frequency.
    """
    try:
        path = Path(filepath) if filepath else _resolve_data_path(ECOMMERCE_FILENAME)
        raw = pd.read_csv(path, low_memory=False)
    except FileNotFoundError as e:
        raise FileNotFoundError(str(e)) from e
    except Exception as e:
        raise RuntimeError(f"Failed to read e-commerce CSV: {e}") from e

    # ── Flexible column detection ──────────────────────────────────────────────
    # Handle both Olist-style and simple date+revenue CSVs.
    date_col  = _detect_date_column(raw)
    sales_col = _detect_sales_column(raw)

    _validate_dataframe(raw, [date_col], "ecommerce")

    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw = raw.dropna(subset=[date_col])

    daily = (
        raw.set_index(date_col)[sales_col]
           .resample("D")
           .sum()
           .rename("daily_revenue")
           .to_frame()
    )

    print(
        f"[load_ecommerce] Loaded {len(daily)} daily records "
        f"({daily.index.min().date()} → {daily.index.max().date()})"
    )
    return daily


def load_sensor(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the raw sensor data CSV with minimal transformation.

    The function:
    1. Locates the file.
    2. Parses the timestamp column.
    3. Returns the raw DataFrame (cleaning happens in preprocessing.py).

    Parameters
    ----------
    filepath : str | None
        Explicit path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw sensor data with a parsed (but not yet cleaned) DatetimeIndex.
    """
    try:
        path = Path(filepath) if filepath else _resolve_data_path(SENSOR_FILENAME)
        raw  = pd.read_csv(path, low_memory=False)
    except FileNotFoundError as e:
        raise FileNotFoundError(str(e)) from e
    except Exception as e:
        raise RuntimeError(f"Failed to read sensor CSV: {e}") from e

    ts_col = _detect_timestamp_column(raw)
    raw[ts_col] = pd.to_datetime(raw[ts_col], errors="coerce")
    raw = raw.rename(columns={ts_col: "timestamp"})
    raw = raw.sort_values("timestamp").reset_index(drop=True)

    print(
        f"[load_sensor] Loaded {len(raw)} rows, "
        f"{raw.shape[1]} columns. "
        f"Timestamp range: {raw['timestamp'].min()} → {raw['timestamp'].max()}"
    )
    return raw


# ── Column-name detection helpers ──────────────────────────────────────────────

def _detect_date_column(df: pd.DataFrame) -> str:
    """Return the first column whose name contains 'date' or 'timestamp'."""
    for col in df.columns:
        if any(kw in col.lower() for kw in ("date", "timestamp", "time", "day")):
            return col
    # Fallback: first column
    return df.columns[0]


def _detect_sales_column(df: pd.DataFrame) -> str:
    """Return the first numeric column whose name suggests revenue / sales."""
    for col in df.columns:
        if any(kw in col.lower() for kw in ("revenue", "sales", "price", "amount", "value", "total")):
            return col
    # Fallback: first numeric column excluding any date column
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        return numeric_cols[0]
    raise ValueError("Cannot detect a sales/revenue column in the e-commerce dataset.")


def _detect_timestamp_column(df: pd.DataFrame) -> str:
    """Return the timestamp column from a sensor DataFrame."""
    for col in df.columns:
        if any(kw in col.lower() for kw in ("timestamp", "time", "date", "datetime")):
            return col
    return df.columns[0]
