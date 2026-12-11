# Home Credit Default Risk — Leak-Free Binary Classification Pipeline

**Course:** Data Science (Fall 2026) — National University of Computer & Emerging Sciences (FAST-NUCES)  
**Instructors:** Dr. Rabia Maqsood, Mrs. Faryal Saud  

## 1. Repository Structure
```text
├── app.py                              # Interactive Streamlit Dashboard (accepts .ipynb notebooks)
├── requirements.txt                    # Pinned Python dependencies
├── .gitignore                          # Excludes raw CSVs (home-credit-default-risk/)
├── data/
│   └── cleaned/                        # Cleaned & feature-engineered splits (.csv.gz + JSON summaries)
├── models/                             # Saved preprocessor, best models, leaderboard & odds ratios
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Phase 1: Missingness taxonomy, anomalies, 70/15/15 split
│   ├── 02_eda_statistical_testing.ipynb# Phase 2: Target imbalance, KDEs, Mann-Whitney U, Chi2, Heatmap
│   ├── 03_feature_engineering_pipeline.ipynb # Phase 3: 11 domain features & ColumnTransformer
│   └── 04_modeling_evaluation_explainability.ipynb # Phase 4 & 5: OLS diagnostic, LogReg, Trees, ROC/PR, Odds Ratios
├── reports/
│   ├── DS_Final_Project_Report.pdf     # Consolidated PDF report (starts with Work Distribution page)
│   └── figures/                        # High-resolution diagnostic & EDA figures
├── slides/
│   └── viva_presentation_outline.md    # Viva presentation slide deck outline
└── src/
    ├── config.py                       # Paths & constants
    ├── cleaning.py                     # Phase 1 leak-free cleaning helpers
    ├── features.py                     # Phase 3 domain features & ColumnTransformer
    ├── nb_runner.py                    # Programmatic notebook executor
    └── build_report.py                 # Consolidated PDF report generator
```

## 2. Dataset Acquisition
1. Download the **Home Credit Default Risk** dataset (`application_train.csv`, `application_test.csv`, `HomeCredit_columns_description.csv`) from Google Classroom (GCR) / Kaggle.
2. Place the raw CSV files under `home-credit-default-risk/home-credit-default-risk/`.
3. Raw CSVs are excluded from version control via `.gitignore`. Cleaned, leak-free splits are stored in `data/cleaned/`.

## 3. Setup & Reproduction
```bash
pip install -r requirements.txt

# Execute notebooks in sequence (or open in JupyterLab / VS Code):
python -c "from pathlib import Path; from src.nb_runner import execute_notebook; [execute_notebook(p, Path.cwd()) for p in sorted(Path('notebooks').glob('*.ipynb'))]"

# Regenerate consolidated PDF report:
python -m src.build_report
```

## 4. Interactive Notebook Dashboard
Launch the Streamlit dashboard, which **accepts any `.ipynb` notebook** (via file upload or workspace selection) and renders its markdown narrative, code cells, tables, embedded figures, model leaderboard, and live applicant risk scorer:
```bash
streamlit run app.py
```

## 5. Final Model Leaderboard (Held-Out Test Set, n = 46,127)
| Model Name | CV ROC-AUC (mean ± std) | Test ROC-AUC | Tuned Threshold | Default (0.50) P / R / F1 | Tuned P / R / F1 | Log-Loss | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (iter=150, depth=6)** | 0.7623 ± 0.0065 | **0.7677** | 0.170 | 0.579 / 0.017 / 0.032 | **0.265 / 0.384 / 0.314** | **0.2435** | **0.0674** |
| LogReg L1 Lasso (C=0.1) | 0.7507 ± 0.0062 | 0.7536 | 0.155 | 0.508 / 0.009 / 0.017 | 0.235 / 0.390 / 0.293 | 0.2477 | 0.0682 |
| RandomForest (100 trees, depth=12, balanced) | 0.7488 ± 0.0058 | 0.7524 | 0.634 | 0.175 / 0.633 / 0.274 | 0.241 / 0.372 / 0.293 | 0.5548 | 0.1861 |
| LogReg L2 Balanced (C=10.0) | 0.7482 ± 0.0066 | 0.7510 | 0.687 | 0.162 / 0.682 / 0.262 | 0.242 / 0.367 / 0.292 | 0.5908 | 0.2022 |
| LogReg L2 Ridge (C=10.0) | 0.7475 ± 0.0062 | 0.7503 | 0.159 | 0.500 / 0.009 / 0.017 | 0.239 / 0.374 / 0.292 | 0.2486 | 0.0684 |
| LogReg Vanilla MLE (C=1e6) | 0.7476 ± 0.0061 | 0.7501 | 0.162 | 0.514 / 0.010 / 0.019 | 0.240 / 0.367 / 0.290 | 0.2487 | 0.0684 |
| DecisionTree (depth=6, balanced) | 0.7239 ± 0.0057 | 0.7306 | 0.664 | 0.154 / 0.667 / 0.250 | 0.225 / 0.368 / 0.279 | 0.6033 | 0.2078 |
