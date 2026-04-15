# prompts.md — AI Usage Compliance Log

**Assignment:** Week 08 · Monday — Time Series & Predictive Modeling  
**Policy:** Every AI-assisted step must document the exact prompt, an accuracy verdict, and a description of modifications made.

---

## Prompt 1 — Data Loader Module

**Prompt used:**
> "Write a Python data_loader.py module for loading ecommerce_sales_ts.csv and sensor_data.csv without hardcoded paths. It should auto-discover files by searching the working directory and script directory. Include a flexible column detection function that handles different CSV schemas. Add docstrings and defensive try/except handling."

**Was the output correct?**  
Mostly yes. The auto-discovery logic and column detection were sound.

**What I modified and why:**
- The AI output used `glob.glob()` for discovery; I replaced it with a cleaner loop over `Path.cwd()` parent chain — more readable and consistent.
- Added `_detect_sales_column()` to handle the Olist dataset (which has `order_purchase_timestamp` and requires a `payment_value` aggregation) as well as simpler CSVs.
- The original used `print()` for errors instead of raising exceptions — changed to proper `FileNotFoundError` and `RuntimeError` raises so the notebook fails loudly rather than silently.

---

## Prompt 2 — Stationarity and Decomposition

**Prompt used:**
> "Write a function run_adf_test(series, label) that runs the Augmented Dickey-Fuller test using statsmodels and prints a human-readable verdict. Also write plot_decomposition(series, period, save_path) using seasonal_decompose with additive model. Add clear business commentary in print statements."

**Was the output correct?**  
Yes, the ADF test logic was correct.

**What I modified and why:**
- The AI used `model='additive'` hardcoded inline — moved it to a module-level constant `DECOMPOSE_MODEL` to comply with the "no magic numbers" rule.
- The AI's decomposition plot didn't share x-axes across subplots, making the alignment misleading — added `sharex=True`.
- Added `extrapolate_trend='freq'` to avoid NaN at the edges of the trend component (which would break the plot silently).

---

## Prompt 3 — ARIMA Grid Search

**Prompt used:**
> "Write a select_arima_order(train, valid) function that grid searches p in 0-3, d in 0-1, q in 0-3 using itertools.product, fits ARIMA from statsmodels for each combination, measures RMSE on the validation set, and returns the best (p,d,q). Add error handling for non-invertible models."

**Was the output correct?**  
Partially. The grid search logic was correct.

**What I modified and why:**
- The AI wrapped the inner loop in a try/except that caught ALL exceptions and re-raised — this would have crashed on non-convergence.  Changed to `continue` on any fitting exception (non-invertible models must be silently skipped).
- The AI evaluated on the validation set by forecasting 1-step at a time in a loop (slow).  Replaced with a single `model.forecast(steps=n_valid)` call — functionally equivalent and orders of magnitude faster.
- Added `range` constants (`AR_RANGE`, `DIFF_RANGE`, `MA_RANGE`) at module level to avoid magic numbers inside the function.

---

## Prompt 4 — Sensor Feature Engineering

**Prompt used:**
> "Write engineer_sensor_features(df) that creates rolling mean, rolling std (windows: 6, 12, 24), and lag features (lags: 1, 6, 12) for all sensor columns. Exclude timestamp and machine_status. Drop rows with NaN created by the lag operation. Add docstrings explaining the business rationale."

**Was the output correct?**  
Yes, the feature engineering was correct.

**What I modified and why:**
- The AI used `df.rolling(w).mean()` without `min_periods=1` — this creates NaN for the first `w-1` rows and then dropna() at the end discards too many rows.  Changed to `min_periods=1` for rolling aggregates (only lag features need dropna).
- The AI's docstring said "drop rows with NaN" without explaining why — expanded the explanation to mention that lag features create NaN at the start of the series, which is structurally unavoidable.
- Added `ROLLING_WINDOWS` and `LAG_STEPS` module-level constants to replace inline `[6, 12, 24]` and `[1, 6, 12]` literals.

---

## Prompt 5 — Cost Optimisation (Sub-step 7)

**Prompt used:**
> "Write find_cost_optimal_threshold(pipeline, X_test, y_test, cost_miss, cost_alarm, save_path) that sweeps thresholds from 0.01 to 0.99, computes business cost at each threshold (cost_miss * FN + cost_alarm * FP), finds the minimum cost threshold, and compares it to the F1-optimal threshold. Plot both on a dual-axis chart. Scale costs to a 100,000 sensor fleet."

**Was the output correct?**  
Mostly yes. The threshold sweep and plot were correct.

**What I modified and why:**
- The AI computed cost per threshold but didn't normalise by test-set size, making comparisons between runs with different test sizes meaningless.  Added per-sensor normalisation (`/ len(y_test)`).
- The AI's dual-axis plot used the same colour for both lines, making them hard to distinguish.  Changed to `crimson` for cost and `steelblue` for F1.
- The AI's business commentary only mentioned that the thresholds "may differ."  I expanded this with the quantitative explanation: FN costs 20× FP, so the cost-optimal threshold is pushed lower to favour recall — and why this makes F1 a poor production optimisation target.
- Added `labels=[0, 1]` to `confusion_matrix()` call to prevent crashes on test batches where one class might be absent.

---

## General Notes

- All AI suggestions were reviewed for correctness against statsmodels and scikit-learn documentation before inclusion.
- The modular structure (`src/` directory, one class of logic per file) was entirely human-designed — the AI generated functions but the architecture was specified in the prompts.
- No AI output was submitted raw.  Every function was read, tested mentally, and modified where needed.
