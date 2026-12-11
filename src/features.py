"""Phase 3: Domain feature engineering and leak-free ColumnTransformer pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

from src.config import ID_COL, RANDOM_STATE, TARGET_COL

DOMAIN_FEATURES = [
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_TERM",
    "GOODS_CREDIT_RATIO",
    "INCOME_PER_PERSON",
    "EMPLOYED_TO_AGE_RATIO",
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_STD",
    "EXT_SOURCE_MIN",
    "EXT_SOURCE_MAX",
    "DOCUMENTS_COUNT",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic financial ratios and credit-bureau aggregations."""
    out = df.copy()

    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / (out["AMT_INCOME_TOTAL"] + 1.0)
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / (out["AMT_INCOME_TOTAL"] + 1.0)
    out["CREDIT_TERM"] = out["AMT_ANNUITY"] / (out["AMT_CREDIT"] + 1.0)
    out["GOODS_CREDIT_RATIO"] = out["AMT_CREDIT"] / (out["AMT_GOODS_PRICE"] + 1.0)

    fam = out["CNT_FAM_MEMBERS"].fillna(1.0).clip(lower=1.0)
    out["INCOME_PER_PERSON"] = out["AMT_INCOME_TOTAL"] / fam
    out["EMPLOYED_TO_AGE_RATIO"] = out["YEARS_EMPLOYED"] / (out["AGE_YEARS"] + 1e-5)

    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in out.columns]
    if ext_cols:
        out["EXT_SOURCE_MEAN"] = out[ext_cols].mean(axis=1)
        out["EXT_SOURCE_STD"] = out[ext_cols].std(axis=1).fillna(0.0)
        out["EXT_SOURCE_MIN"] = out[ext_cols].min(axis=1)
        out["EXT_SOURCE_MAX"] = out[ext_cols].max(axis=1)

    doc_cols = [c for c in out.columns if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        out["DOCUMENTS_COUNT"] = out[doc_cols].sum(axis=1)

    return out


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Split feature columns into numeric, low-cardinality cat, and high-cardinality cat."""
    drop_raw_days = {
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_ID_PUBLISH",
        "DAYS_REGISTRATION",
        "DAYS_LAST_PHONE_CHANGE",
    }
    feature_cols = [
        c for c in df.columns if c not in {ID_COL, TARGET_COL} and c not in drop_raw_days
    ]

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    low_card_cats = [c for c in cat_cols if df[c].nunique(dropna=True) <= 10]
    high_card_cats = [c for c in cat_cols if df[c].nunique(dropna=True) > 10]
    return num_cols, low_card_cats, high_card_cats


def build_preprocessing_pipeline(
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, dict[str, list[str]]]:
    """Build ColumnTransformer with RobustScaler, OHE (low-card), and in-fold TargetEncoder (high-card)."""
    num_cols, low_card_cats, high_card_cats = get_feature_columns(X_train)

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    low_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    high_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("target_enc", TargetEncoder(smooth="auto", cv=5, random_state=RANDOM_STATE)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("low_cat", low_cat_pipe, low_card_cats),
            ("high_cat", high_cat_pipe, high_card_cats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    groups = {
        "numeric": num_cols,
        "low_cardinality_cat": low_card_cats,
        "high_cardinality_cat": high_card_cats,
    }
    return preprocessor, groups
