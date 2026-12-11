"""Phase 1: Leak-free data cleaning utilities for Home Credit Default Risk."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ID_COL, RANDOM_STATE, RAW_DATA_DIR, TARGET_COL


def load_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw train, test, and column description CSVs."""
    train_df = pd.read_csv(RAW_DATA_DIR / "application_train.csv")
    test_df = pd.read_csv(RAW_DATA_DIR / "application_test.csv")
    desc_df = pd.read_csv(RAW_DATA_DIR / "HomeCredit_columns_description.csv", encoding="latin1")
    return train_df, test_df, desc_df


def build_missing_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify missingness and classify columns into Structural, MAR, or MCAR."""
    miss_cnt = df.isna().sum()
    miss_pct = (miss_cnt / len(df)) * 100.0
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": miss_cnt.values,
            "missing_pct": miss_pct.values,
        }
    )
    summary = summary[summary["missing_count"] > 0].sort_values("missing_pct", ascending=False)

    building_suffixes = ("_AVG", "_MODE", "_MEDI")

    def _classify(col: str, pct: float) -> str:
        if col == "OWN_CAR_AGE" or col.endswith(building_suffixes) or col.startswith("AMT_REQ_CREDIT_BUREAU"):
            return "Structural Null"
        if pct >= 1.0:
            return "MAR (Missing at Random)"
        return "MCAR (Missing Completely at Random)"

    summary["taxonomy"] = [
        _classify(c, p) for c, p in zip(summary["column"], summary["missing_pct"])
    ]
    return summary.reset_index(drop=True)


def get_columns_to_drop(
    train_df: pd.DataFrame, threshold_pct: float = 60.0
) -> list[str]:
    """Identify extreme-missingness columns (>60%), preserving domain-critical predictors."""
    protected = {"OWN_CAR_AGE", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}
    miss_pct = train_df.isna().mean() * 100.0
    to_drop = [
        col
        for col, pct in miss_pct.items()
        if pct > threshold_pct and col not in protected and col not in (ID_COL, TARGET_COL)
    ]
    return sorted(to_drop)


def apply_rowwise_cleaning(df: pd.DataFrame, drop_cols: list[str]) -> pd.DataFrame:
    """Apply deterministic, leak-free row-wise cleaning and anomaly fixes."""
    out = df.copy()

    # 1. Missingness indicator flags for key predictors before any imputation
    key_miss_cols = [
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "OCCUPATION_TYPE",
        "OWN_CAR_AGE",
        "AMT_REQ_CREDIT_BUREAU_YEAR",
    ]
    for col in key_miss_cols:
        if col in out.columns:
            out[f"{col}_IS_MISSING"] = out[col].isna().astype(np.int8)

    # 2. Structural null handling for OWN_CAR_AGE when applicant does not own a car
    if "OWN_CAR_AGE" in out.columns and "FLAG_OWN_CAR" in out.columns:
        out.loc[out["FLAG_OWN_CAR"] == "N", "OWN_CAR_AGE"] = 0.0

    # 3. DAYS_EMPLOYED == 365243 sentinel anomaly fix
    if "DAYS_EMPLOYED" in out.columns:
        out["DAYS_EMPLOYED_ANOM"] = (out["DAYS_EMPLOYED"] == 365243).astype(np.int8)
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)
        out["YEARS_EMPLOYED"] = -out["DAYS_EMPLOYED"] / 365.25

    # 4. Convert negative day counts to positive interpretable scales
    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.25
    if "DAYS_ID_PUBLISH" in out.columns:
        out["DAYS_ID_PUBLISH_POS"] = -out["DAYS_ID_PUBLISH"]
    if "DAYS_REGISTRATION" in out.columns:
        out["DAYS_REGISTRATION_POS"] = -out["DAYS_REGISTRATION"]
    if "DAYS_LAST_PHONE_CHANGE" in out.columns:
        out["DAYS_LAST_PHONE_CHANGE_POS"] = -out["DAYS_LAST_PHONE_CHANGE"]

    # 5. Rare categorical entry fixes
    if "CODE_GENDER" in out.columns:
        out["CODE_GENDER"] = out["CODE_GENDER"].replace("XNA", np.nan)
    if "ORGANIZATION_TYPE" in out.columns:
        out["ORGANIZATION_TYPE"] = out["ORGANIZATION_TYPE"].replace(
            "XNA", "Pensioner_Unemployed"
        )

    # 6. Deterministic log1p transforms for skewed monetary amounts
    for col in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        if col in out.columns:
            out[f"{col}_LOG"] = np.log1p(out[col].clip(lower=0))

    # 7. Drop extreme-missingness columns (and raw negative day columns replaced above)
    cols_present = [c for c in drop_cols if c in out.columns]
    out = out.drop(columns=cols_present)
    return out


def stratified_split_data(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform strict stratified 70/15/15 train/val/test split before fitting any transformers."""
    holdout_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    rel_test = test_size / holdout_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test,
        stratify=temp_df[TARGET_COL],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_apply_winsorization(
    train_df: pd.DataFrame,
    other_dfs: list[pd.DataFrame],
    cols: list[str] | None = None,
    lower_q: float = 0.005,
    upper_q: float = 0.995,
) -> tuple[pd.DataFrame, list[pd.DataFrame], dict[str, tuple[float, float]]]:
    """Fit Winsorization bounds strictly on train_df and apply to all splits."""
    if cols is None:
        cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT"]
    bounds: dict[str, tuple[float, float]] = {}
    train_out = train_df.copy()
    others_out = [d.copy() for d in other_dfs]

    for col in cols:
        if col not in train_out.columns:
            continue
        lo = float(train_out[col].quantile(lower_q))
        hi = float(train_out[col].quantile(upper_q))
        bounds[col] = (lo, hi)
        train_out[f"{col}_WINSOR"] = train_out[col].clip(lower=lo, upper=hi)
        for d in others_out:
            d[f"{col}_WINSOR"] = d[col].clip(lower=lo, upper=hi)

    return train_out, others_out, bounds
