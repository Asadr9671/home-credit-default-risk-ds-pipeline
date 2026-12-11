"""Interactive Streamlit Dashboard for Home Credit Default Risk Project.

Accepts any Jupyter Notebook (.ipynb) via file upload or workspace selection,
parses markdown, code, tabular outputs, and embedded PNG figures dynamically,
and integrates the Model Leaderboard, Explainability, and Cleaned Data Explorer.
"""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
CLEANED_DIR = ROOT_DIR / "data" / "cleaned"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Home Credit Default Risk — Notebook & Model Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def parse_notebook(nb_node: nbformat.NotebookNode) -> dict:
    """Extract structured cells, plots, tables, and summary stats from a notebook."""
    parsed_cells = []
    all_plots = []
    current_heading = "Notebook Output"
    code_count = 0
    md_count = 0
    table_count = 0

    for idx, cell in enumerate(nb_node.cells):
        ctype = cell.get("cell_type", "")
        source = cell.get("source", "")
        if ctype == "markdown":
            md_count += 1
            for line in source.splitlines():
                if line.strip().startswith("#"):
                    current_heading = line.strip().lstrip("#").strip()
                    break
            parsed_cells.append({"idx": idx, "type": "markdown", "source": source, "outputs": []})
        elif ctype == "code":
            code_count += 1
            cell_outputs = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type", "")
                if otype == "stream":
                    text = out.get("text", "")
                    if isinstance(text, list):
                        text = "".join(text)
                    cell_outputs.append({"kind": "text", "content": text})
                elif otype in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "image/png" in data:
                        b64_str = data["image/png"]
                        if isinstance(b64_str, list):
                            b64_str = "".join(b64_str)
                        img_bytes = base64.b64decode(b64_str)
                        cell_outputs.append({"kind": "image", "content": img_bytes})
                        all_plots.append({"heading": current_heading, "cell_idx": idx, "bytes": img_bytes})
                    elif "text/html" in data:
                        html_str = data["text/html"]
                        if isinstance(html_str, list):
                            html_str = "".join(html_str)
                        table_count += 1
                        cell_outputs.append({"kind": "html", "content": html_str})
                    elif "text/plain" in data:
                        txt_str = data["text/plain"]
                        if isinstance(txt_str, list):
                            txt_str = "".join(txt_str)
                        cell_outputs.append({"kind": "text", "content": txt_str})
                elif otype == "error":
                    tb = "\n".join(out.get("traceback", []))
                    cell_outputs.append({"kind": "error", "content": tb})

            parsed_cells.append({
                "idx": idx,
                "type": "code",
                "execution_count": cell.get("execution_count"),
                "source": source,
                "outputs": cell_outputs,
            })

    return {
        "cells": parsed_cells,
        "plots": all_plots,
        "stats": {
            "total_cells": len(nb_node.cells),
            "markdown_cells": md_count,
            "code_cells": code_count,
            "plots": len(all_plots),
            "tables": table_count,
        },
    }


@st.cache_data(show_spinner=False)
def load_leaderboard() -> pd.DataFrame | None:
    path = MODELS_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_odds_ratios() -> pd.DataFrame | None:
    path = MODELS_DIR / "odds_ratios.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_sample_cleaned(split_name: str, nrows: int = 200) -> pd.DataFrame | None:
    path = CLEANED_DIR / f"{split_name}_fe.csv.gz"
    if not path.exists():
        path = CLEANED_DIR / f"{split_name}_cleaned.csv.gz"
    return pd.read_csv(path, nrows=nrows) if path.exists() else None


def main() -> None:
    st.title("📊 Home Credit Default Risk — Interactive Notebook & Model Dashboard")
    st.caption("Upload any project `.ipynb` notebook or select a phase notebook from `notebooks/` to inspect narrative, outputs, plots, and model results.")

    with st.sidebar:
        st.header("1. Notebook Input")
        uploaded_nb = st.file_uploader("Upload Jupyter Notebook (.ipynb)", type=["ipynb"])

        local_nbs = sorted(NOTEBOOKS_DIR.glob("*.ipynb")) if NOTEBOOKS_DIR.exists() else []
        local_names = [p.name for p in local_nbs]
        selected_local = st.selectbox(
            "Or select workspace notebook:",
            options=local_names if local_names else ["(No notebooks found)"],
            disabled=len(local_names) == 0,
        )

        st.divider()
        st.header("2. Display Options")
        show_code = st.checkbox("Show Python code cells", value=True)
        show_stdout = st.checkbox("Show stdout logs", value=True)

    nb_node = None
    active_nb_name = None

    if uploaded_nb is not None:
        nb_node = nbformat.read(uploaded_nb, as_version=4)
        active_nb_name = f"Uploaded: {uploaded_nb.name}"
    elif local_names and selected_local in local_names:
        nb_path = NOTEBOOKS_DIR / selected_local
        nb_node = nbformat.read(nb_path, as_version=4)
        active_nb_name = f"Workspace: {selected_local}"

    tab_nb, tab_gallery, tab_models, tab_data = st.tabs([
        "📓 Notebook Viewer",
        "🖼️ Plots Gallery",
        "🏆 Model Leaderboard & Odds Ratios",
        "🗂️ Cleaned Data & Risk Scorer",
    ])

    with tab_nb:
        if nb_node is None:
            st.info("Upload a `.ipynb` file in the sidebar or add notebooks to `notebooks/`.")
        else:
            parsed = parse_notebook(nb_node)
            stats = parsed["stats"]
            st.subheader(active_nb_name)
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Cells", stats["total_cells"])
            c2.metric("Markdown Cells", stats["markdown_cells"])
            c3.metric("Code Cells", stats["code_cells"])
            c4.metric("Executed Plots", stats["plots"])
            c5.metric("Rich Tables", stats["tables"])
            st.divider()

            for cell in parsed["cells"]:
                if cell["type"] == "markdown":
                    st.markdown(cell["source"])
                elif cell["type"] == "code":
                    if show_code and cell["source"].strip():
                        exec_lbl = f"In [{cell['execution_count'] or ' '}]"
                        with st.expander(f"Code {exec_lbl}", expanded=False):
                            st.code(cell["source"], language="python")
                    for out in cell["outputs"]:
                        if out["kind"] == "image":
                            st.image(Image.open(BytesIO(out["content"])), use_container_width=True)
                        elif out["kind"] == "html":
                            st.markdown(out["content"], unsafe_allow_html=True)
                        elif out["kind"] == "text" and show_stdout and out["content"].strip():
                            st.code(out["content"], language="text")
                        elif out["kind"] == "error":
                            st.error(out["content"])

    with tab_gallery:
        if nb_node is None:
            st.info("Select or upload a notebook to view its extracted plots.")
        else:
            parsed = parse_notebook(nb_node)
            plots = parsed["plots"]
            if not plots:
                st.warning("No embedded PNG figures found in this notebook's cell outputs.")
            else:
                st.subheader(f"Extracted Figures ({len(plots)}) — {active_nb_name}")
                cols = st.columns(2)
                for i, item in enumerate(plots):
                    with cols[i % 2]:
                        st.markdown(f"**{item['heading']}** *(Cell {item['cell_idx']})*")
                        st.image(Image.open(BytesIO(item["bytes"])), use_container_width=True)

    with tab_models:
        lb_df = load_leaderboard()
        or_df = load_odds_ratios()
        if lb_df is None:
            st.warning("Model comparison results not found yet. Run `04_modeling_evaluation_explainability.ipynb`.")
        else:
            st.subheader("Mandatory Model Comparison Leaderboard")
            st.dataframe(lb_df, use_container_width=True, hide_index=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Test ROC-AUC by Model**")
                chart_df = lb_df.set_index("Model Name")[["Test ROC-AUC"]].sort_values("Test ROC-AUC")
                st.bar_chart(chart_df)
            with col_b:
                st.markdown("**Calibration: Log-Loss & Brier Score (Lower is Better)**")
                cal_df = lb_df.set_index("Model Name")[["Log-Loss", "Brier Score"]]
                st.bar_chart(cal_df)

            if (FIGURES_DIR / "phase5_combined_roc_pr_cal.png").exists():
                st.image(str(FIGURES_DIR / "phase5_combined_roc_pr_cal.png"), caption="Combined ROC, Precision-Recall & Calibration Curves", use_container_width=True)

            if or_df is not None:
                st.subheader("Logistic Regression Odds Ratios (Interpretability)")
                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown("**Top 10 Risk-Increasing Features (Odds Ratio > 1)**")
                    st.dataframe(or_df.head(10)[["feature", "coef_beta", "odds_ratio"]], use_container_width=True, hide_index=True)
                with c_right:
                    st.markdown("**Top 10 Protective Features (Odds Ratio < 1)**")
                    st.dataframe(or_df.tail(10).iloc[::-1][["feature", "coef_beta", "odds_ratio"]], use_container_width=True, hide_index=True)

    with tab_data:
        summary_path = CLEANED_DIR / "cleaning_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            st.subheader("Cleaned Dataset Splits Summary")
            splits_df = pd.DataFrame(summary["splits"]).T.reset_index().rename(columns={"index": "Split"})
            st.dataframe(splits_df, use_container_width=True, hide_index=True)

        split_choice = st.selectbox("Preview Cleaned Split:", ["train", "val", "test", "application_test"])
        sample_df = load_sample_cleaned(split_choice, nrows=100)
        if sample_df is not None:
            st.dataframe(sample_df.head(25), use_container_width=True)

            best_model_path = MODELS_DIR / "best_model.joblib"
            prep_path = MODELS_DIR / "preprocessor.joblib"
            meta_path = MODELS_DIR / "metadata.json"
            if best_model_path.exists() and prep_path.exists() and meta_path.exists() and "CREDIT_INCOME_RATIO" in sample_df.columns:
                st.divider()
                st.subheader("Live Applicant Risk Scorer (Held-Out Sample)")
                meta = json.loads(meta_path.read_text())
                row_idx = st.slider("Select applicant row index from preview:", 0, min(len(sample_df) - 1, 99), 0)
                row_df = sample_df.iloc[[row_idx]].copy()
                drop_cols = [c for c in ["TARGET", "SK_ID_CURR"] if c in row_df.columns]
                X_row = row_df.drop(columns=drop_cols)

                prep = joblib.load(prep_path)
                clf = joblib.load(best_model_path)
                prob = float(clf.predict_proba(prep.transform(X_row))[0, 1])
                thresh = float(meta["best_overall_threshold"])
                decision = "HIGH RISK (Flag / Review)" if prob >= thresh else "LOW RISK (Approve)"

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Default Prob", f"{prob*100:.2f}%")
                m2.metric("Decision Threshold", f"{thresh:.3f}")
                m3.metric("Credit Decision", decision)
                if "TARGET" in row_df.columns:
                    st.caption(f"Ground Truth TARGET = {int(row_df['TARGET'].iloc[0])} | Model: {meta['best_overall_model']}")


if __name__ == "__main__":
    main()
