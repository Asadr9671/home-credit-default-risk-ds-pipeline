# Viva Presentation Outline — Home Credit Default Risk

## Slide 1: Title & Work Distribution
- **Project:** Leak-Free Credit Default Risk Classification Pipeline
- **Dataset:** Home Credit Default Risk (`application_train.csv`: 307,511 × 122; `application_test.csv`: 48,744 × 121)
- **Work Distribution:** Member 1 (`22F-3390`) & Member 2

## Slide 2: Phase 1 — Data Cleaning & Anti-Leakage Protocol
- `DAYS_EMPLOYED == 365243` sentinel (55,374 rows) flagged via `DAYS_EMPLOYED_ANOM` & replaced with `NaN`
- Missingness Taxonomy: Structural (`OWN_CAR_AGE`, building `*_AVG`/`*_MODE`/`*_MEDI`), MAR (`EXT_SOURCE_1/3`), MCAR (`AMT_ANNUITY`)
- Dropped 16 columns >60% missingness; preserved `EXT_SOURCE_1` and `OWN_CAR_AGE`
- Strict 70/15/15 stratified split **before** fitting Winsorization, imputation, encoding, or scaling

## Slide 3: Phase 2 — EDA & Statistical Testing
- Target Imbalance: 8.07% defaulters — why Accuracy (91.93% trivial baseline) is mathematically invalid
- Mann-Whitney U & Chi-Square tests confirm statistical significance across `EXT_SOURCE_*`, `AGE_YEARS`, `OCCUPATION_TYPE`, `NAME_EDUCATION_TYPE`
- Multicollinearity audit: `AMT_CREDIT` vs `AMT_GOODS_PRICE` ($r = 0.987$)

## Slide 4: Phase 3 — Domain Feature Engineering & Pipeline
- 11 engineered features (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `EXT_SOURCE_MEAN/STD/MIN/MAX`, etc.)
- `ColumnTransformer`: `RobustScaler` (numerics), `OneHotEncoder` (low-card), in-fold 5-CV `TargetEncoder` (high-card)

## Slide 5: Phase 4 & 5 — Modeling, Leaderboard & Explainability
- Why OLS Linear Regression fails (out-of-range predictions, heteroscedasticity, outlier sensitivity)
- L2 Ridge vs L1 Lasso sparsity vs Decision Tree vs Random Forest vs HistGradientBoosting
- 5-Fold Stratified CV & Held-Out Test Leaderboard (ROC-AUC, Tuned F1, Log-Loss, Brier Score)
- Odds Ratios interpretation & Live Streamlit Notebook Dashboard demo (`app.py`)
