# Credit Default Risk: Ensemble ML & TabNet

> **A machine learning pipeline for predicting loan default probability on the Home Credit dataset, combining gradient boosting ensembles with a deep learning TabNet model.**

---

## Overview

This project addresses the **Home Credit Default Risk** challenge — predicting whether a loan applicant is likely to default. The pipeline covers end-to-end feature engineering across 8 relational tables, SHAP-based feature selection, and a comparative study between classical gradient boosting methods (XGBoost, LightGBM, CatBoost) and a deep tabular model (TabNet).

---

## Dataset

**Source:** [Kaggle — Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)

The dataset spans 8 CSV files:

| File | Description |
|------|-------------|
| `application_train/test.csv` | Main application data with target label |
| `bureau.csv` | Client's previous credits from other institutions |
| `bureau_balance.csv` | Monthly balances of bureau credits |
| `previous_application.csv` | Prior loan applications at Home Credit |
| `POS_CASH_balance.csv` | Monthly POS and cash loan snapshots |
| `installments_payments.csv` | Repayment history |
| `credit_card_balance.csv` | Monthly credit card balances |

- **Training samples:** 307,511 &nbsp;|&nbsp; **Test samples:** 48,744  
- **Target:** Binary (`1` = default, `0` = no default) — ~8% positive class

---

## Pipeline

### 1. Multi-Table Feature Engineering
All auxiliary tables are aggregated per `SK_ID_CURR` and merged into a single flat table. Key aggregations include:
- Bureau credit counts, sums, active loan rates, bad-status flags
- Installment payment delays and amount deviations
- POS cash loan overdue counts and completion rates
- Credit card utilization and drawing behavior

After merging: **157 features**.

### 2. Preprocessing
- Categorical variables (16 columns) encoded using `OneHotEncoder` fitted only on training data → **286 features**
- Feature names sanitized to remove characters illegal for LightGBM/XGBoost
- Infinities and NaNs replaced with `0`

### 3. Handcrafted Feature Engineering
Domain-driven features added to capture financial risk signals:

- `EXT_SOURCES_MEAN / STD / MAX / MIN` — aggregated external credit scores
- `CREDIT_INCOME_RATIO` — loan amount relative to income
- `ANNUITY_INCOME_RATIO` — monthly repayment burden
- `ANNUITY_CREDIT_RATIO` — loan duration proxy
- `GOODS_CREDIT_DIFF` — financing gap indicator
- Age, employment tenure, and registration date ratios

### 4. SHAP-Based Feature Selection
A baseline LightGBM model was trained and SHAP values computed on a 3,000-sample subset. Features with mean absolute SHAP < `0.009` were dropped.

- **Dropped:** 229 low-importance features  
- **Final feature count:** 73

### 5. Models

#### Gradient Boosting Ensemble
Three models trained with identical hyperparameters (`n_estimators=500`, `learning_rate=0.05`, `max_depth=6`) and averaged via soft voting:

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| LightGBM | 0.7821 | 92.01% |
| XGBoost | 0.7830 | 92.01% |
| CatBoost | — | — |
| **Ensemble (avg)** | **0.7860** | **92.03%** |

#### TabNet (Deep Learning)
PyTorch-based attention mechanism for tabular data:
- Architecture: `n_d=32`, `n_a=32`, `n_steps=5`, `gamma=1.5`, `lambda_sparse=1e-4`
- Features standard-scaled before input
- Early stopping at epoch 212 (best epoch: 162)

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| **TabNet** | **0.7627** | **91.95%** |

---

## Results Summary

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| LightGBM | 0.7821 | 92.01% |
| XGBoost | 0.7830 | 92.01% |
| **Ensemble (XGB + LGBM + CatBoost)** | **0.7860** | **92.03%** |
| TabNet | 0.7627 | 91.95% |

The gradient boosting ensemble achieves the best ROC-AUC. TabNet shows competitive performance without any manual feature engineering, demonstrating the viability of deep tabular learning on this domain.

---


## Key Techniques

- **Multi-table relational feature engineering** across 8 source files
- **Leakage-safe encoding** — OHE fitted exclusively on training data
- **SHAP-based feature pruning** — reduces feature space by ~80% while preserving predictive power
- **Soft-voting ensemble** — averages predicted probabilities from XGBoost, LightGBM, and CatBoost
- **TabNet** — attention-based deep learning for tabular data (PyTorch)

---

## Citation

If you use this work, please cite:

```

