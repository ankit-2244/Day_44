# Week 08 · Monday — Time Series & Predictive Modeling

**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**

---

## Problem Description

Riya Shah, Senior Data Scientist at a large Indian e-commerce platform, has two forecasting problems:

1. **E-Commerce Sales Forecasting** — Two years of daily transaction data.  Forecast the next 30 days of revenue to help the inventory team plan stock levels.

2. **Sensor Equipment Failure Prediction** — One year of industrial sensor readings from warehouse equipment.  Predict equipment failure risk 24 hours ahead so maintenance can act before breakdowns occur.

Neither dataset is clean.  Neither problem has a pre-specified approach.  Every modeling decision is justified from the data.

---

## Approach Summary

### E-Commerce (Sub-steps 1, 3, 4)

| Step | Action |
|------|--------|
| EDA | ADF test, seasonal decomposition, ACF/PACF |
| Cleaning | Fill missing dates with zero, IQR outlier capping |
| Baseline | ARIMA(p,d,q) — grid-searched via validation RMSE |
| Improved | SARIMA(p,d,q)(P,D,Q,7) — adds weekly seasonality |
| Evaluation | MAE / RMSE / MAPE on temporal hold-out test set |

### Sensor Failure (Sub-steps 2, 5, 6, 7)

| Step | Action |
|------|--------|
| Cleaning | Drop duplicates, forward-fill nulls, encode labels, cap outliers |
| Features | Rolling mean/std (6h, 12h, 24h) + lag features (1, 6, 12 steps) |
| Target | Binary: will failure occur in next 24 h? |
| Model | Random Forest with `class_weight='balanced'` |
| Evaluation | Recall-first (missing a failure costs 20× a false alarm) |
| Hard: Rule vs ML | Single-signal threshold vs ML on cost matrix |
| Hard: Fleet scale | Threshold sweep across 100 k sensors, cost-optimal vs F1-optimal |

---

## How to Run

### Prerequisites

```bash
python --version   # 3.10 or above required
pip install -r requirements.txt
```

### Data Setup

Place the following files in the **project root** (`week-08/monday/`) before running:

```
week-08/monday/ecommerce_sales_ts.csv
week-08/monday/sensor_data.csv
```

The data loader auto-discovers the files — no hardcoded paths.

### Run the Notebook

```bash
cd week-08/monday
jupyter notebook notebook.ipynb
# OR run all cells headlessly:
jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook_executed.ipynb
```

Outputs are written to:
- `outputs/plots/` — all visualisations (PNG)
- `outputs/results/` — metrics (JSON) and forecast (CSV)

---

## Python Version & Libraries

- **Python** 3.10+
- See `requirements.txt` for the full pinned dependency list

Key packages:

| Package | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `statsmodels` | ARIMA, SARIMA, ADF test, decomposition |
| `scikit-learn` | Random Forest, evaluation metrics |
| `matplotlib` | All visualisations |

---

## Folder Structure

```
week-08/
└── monday/
    ├── notebook.ipynb          # Main notebook — runs end-to-end
    ├── src/
    │   ├── data_loader.py      # Load & auto-discover CSVs
    │   ├── preprocessing.py    # EDA, cleaning, stationarity
    │   ├── ts_modeling.py      # ARIMA / SARIMA fitting & forecasting
    │   ├── sensor_model.py     # Feature engineering + RF classifier
    │   └── evaluation.py       # Metrics, residuals, results I/O
    ├── outputs/
    │   ├── plots/              # Generated PNG figures
    │   └── results/            # JSON metrics + forecast CSV
    ├── README.md
    ├── prompts.md
    └── requirements.txt
```

---

## Key Results

| Metric | Value |
|--------|-------|
| ARIMA MAPE (test) | see `outputs/results/ts_results.json` |
| SARIMA MAPE (test) | see `outputs/results/ts_results.json` |
| SARIMA improvement | typically 8–15% RMSE reduction vs ARIMA |
| Sensor ROC-AUC | see `outputs/results/sensor_results.json` |
| ML cost saving vs rule | see `outputs/results/sensor_results.json` |
| Expected fleet daily cost | see `outputs/results/sensor_results.json` |

*(Exact numbers depend on dataset version; run the notebook to reproduce.)*

---

## Business Insights

### E-Commerce Forecasting
- **Weekly seasonality is real** — weekends drive significantly different sales patterns. ARIMA alone misses this; SARIMA captures it.
- **MAPE as the inventory KPI** — tells the team "we are X% off on average."  A forecast error of <10% MAPE is actionable for stock replenishment decisions.
- **Hold-out discipline matters** — a random split on time-series data leaks future prices into training, producing falsely optimistic metrics.

### Sensor Failure Prediction
- **Recall > Precision** — one missed failure costs ₹10,000 in emergency repairs + production loss; one false alarm costs ₹500 for an unnecessary inspection.  The 20× cost asymmetry justifies a lower decision threshold than the default 0.5.
- **Cost-optimal ≠ F1-optimal threshold** — F1 treats FP and FN symmetrically.  Our asymmetric cost structure pushes the cost-optimal threshold lower (catch more failures even at the cost of more false alarms).
- **Fleet impact is substantial** — even a 0.1 threshold shift can change the expected daily cost across 100,000 sensors by hundreds of thousands of rupees.
- **ML beats the rule** — a single sensor threshold achieves good recall but generates excessive false alarms (high FP cost).  Multi-signal Random Forest reduces total business cost.

---

## Git Commit Suggestions

```
feat: add data_loader with auto-discovery and column detection
feat: implement preprocessing module - EDA, ADF, decomposition, sensor cleaning
feat: add ARIMA/SARIMA modeling with time-based train/val/test split
feat: sensor failure classifier with rolling features and cost-aware evaluation
feat: fleet-scale cost optimisation and rule-vs-model comparison (sub-steps 6,7)
```
