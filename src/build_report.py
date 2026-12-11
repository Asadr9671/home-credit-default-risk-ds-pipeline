"""Generate consolidated PDF report: reports/DS_Final_Project_Report.pdf."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import CLEANED_DATA_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR


def _styled_table(
    data: list[list[str]],
    col_widths=None,
    font_size: int = 8,
    center_cols: set[int] | None = None,
) -> Table:
    """Build a ReportLab Table where every cell is a wrapping Paragraph."""
    center_cols = center_cols or set()
    hdr_style_left = ParagraphStyle(
        "TblHdrL", fontName="Helvetica-Bold", fontSize=font_size,
        leading=font_size + 2.5, textColor=colors.whitesmoke, alignment=0,
    )
    hdr_style_ctr = ParagraphStyle(
        "TblHdrC", parent=hdr_style_left, alignment=1,
    )
    cell_style_left = ParagraphStyle(
        "TblCellL", fontName="Helvetica", fontSize=font_size,
        leading=font_size + 2.5, textColor=colors.HexColor("#222222"), alignment=0,
    )
    cell_style_ctr = ParagraphStyle(
        "TblCellC", parent=cell_style_left, alignment=1,
    )

    wrapped_data: list[list[Paragraph]] = []
    for r_idx, row in enumerate(data):
        wrapped_row = []
        for c_idx, val in enumerate(row):
            text = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if r_idx == 0:
                st = hdr_style_ctr if c_idx in center_cols else hdr_style_left
            else:
                st = cell_style_ctr if c_idx in center_cols else cell_style_left
            wrapped_row.append(Paragraph(text, st))
        wrapped_data.append(wrapped_row)

    t = Table(wrapped_data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


def _add_figure(story: list, img_path: Path, caption: str, styles, width: float = 6.3 * inch) -> None:
    if not img_path.exists():
        return
    img = RLImage(str(img_path), width=width, height=width * 0.50, kind="proportional")
    story.append(KeepTogether([img, Paragraph(f"<i>{caption}</i>", styles["Italic"]), Spacer(1, 8)]))


def build_pdf() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = REPORTS_DIR / "DS_Final_Project_Report.pdf"

    clean_sum = json.loads((CLEANED_DATA_DIR / "cleaning_summary.json").read_text())
    eda_sum = json.loads((CLEANED_DATA_DIR / "eda_summary.json").read_text())
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    lb_df = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    or_df = pd.read_csv(MODELS_DIR / "odds_ratios.csv")

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], textColor=colors.HexColor("#1F4E79"), spaceAfter=8)
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=colors.HexColor("#2E75B6"), spaceAfter=6)
    body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )
    story: list = []

    # --- Cover Page ---
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("<b>Home Credit Default Risk: Leak-Free Binary Classification Pipeline</b>", ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=20, leading=26, textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("Consolidated Technical Report — Data Science Course Project (Fall 2026)", styles["Heading2"]))
    story.append(Paragraph("National University of Computer & Emerging Sciences — Department of Computer Science", body))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(f"<b>Best Overall Model:</b> {meta['best_overall_model']} (Test ROC-AUC = {meta['best_overall_test_auc']:.4f})", body))
    story.append(Paragraph(f"<b>Best Logistic Regression:</b> {meta['best_logreg_model']}", body))
    story.append(Paragraph(f"<b>Total Encoded Features:</b> {meta['total_encoded_features']}", body))
    story.append(PageBreak())

    # --- Mandatory Work Distribution Page ---
    story.append(Paragraph("Work Distribution", h1))
    story.append(Paragraph("Per course guidelines, this page documents the division of responsibilities across the 2-member project team:", body))
    wd_data = [
        ["Member", "Roll No / Identifier", "Primary Responsibilities"],
        ["Member 1", "22F-3390", "Phase 1 Data Cleaning & Anti-Leakage Split, Phase 3 Domain Feature Engineering & ColumnTransformer Pipeline, Phase 4 Ensemble Modeling, Streamlit Notebook Dashboard (app.py)"],
        ["Member 2", "[Partner Name / Roll No]", "Phase 2 EDA & Statistical Hypothesis Testing (Mann-Whitney U, Chi-Square), Phase 4 OLS Diagnostic & L1/L2 Regularization Analysis, Phase 5 Odds Ratios & Consolidated PDF Report"],
    ]
    story.append(_styled_table(wd_data, col_widths=[0.9 * inch, 1.5 * inch, 4.7 * inch], font_size=9))
    story.append(PageBreak())

    # --- Phase 1 ---
    story.append(Paragraph("Phase 1: Data Cleaning & Anti-Leakage Split", h1))
    story.append(Paragraph(
        f"Loaded <b>application_train.csv</b> ({clean_sum['raw_train_shape'][0]:,} rows x {clean_sum['raw_train_shape'][1]} cols) "
        f"and <b>application_test.csv</b> ({clean_sum['raw_test_shape'][0]:,} rows x {clean_sum['raw_test_shape'][1]} cols). "
        f"Identified {clean_sum['days_employed_anom_count']:,} sentinel records where <code>DAYS_EMPLOYED == 365243</code>, "
        f"flagged them in <code>DAYS_EMPLOYED_ANOM</code>, and replaced the sentinel with <code>NaN</code>. "
        f"Dropped {clean_sum['dropped_columns_count']} redundant building columns exceeding 60% missingness while preserving "
        f"<code>EXT_SOURCE_1</code> and structurally imputing <code>OWN_CAR_AGE = 0</code> for non-car owners.",
        body,
    ))
    split_rows = [["Split", "Rows", "Columns", "TARGET=1 Rate"]]
    for sname, sinfo in clean_sum["splits"].items():
        trate = f"{sinfo['target_rate']*100:.4f}%" if "target_rate" in sinfo else "Unlabelled"
        split_rows.append([sname, f"{sinfo['rows']:,}", str(sinfo["cols"]), trate])
    story.append(_styled_table(split_rows, col_widths=[2.0 * inch, 1.7 * inch, 1.4 * inch, 2.0 * inch], font_size=9, center_cols={1, 2, 3}))
    story.append(Spacer(1, 10))
    _add_figure(story, FIGURES_DIR / "phase1_missingness_taxonomy.png", "Figure 1.1: Top 20 incomplete features by missingness taxonomy.", styles)
    _add_figure(story, FIGURES_DIR / "phase1_outlier_remediation.png", "Figure 1.2: Winsorized vs log1p-transformed AMT_INCOME_TOTAL.", styles)
    story.append(PageBreak())

    # --- Phase 2 ---
    story.append(Paragraph("Phase 2: Exploratory Data Analysis & Statistical Testing", h1))
    story.append(Paragraph(
        f"On the 70% training split (n = 215,257), default rate is <b>{eda_sum['target_rate_pct']:.2f}%</b> "
        f"({eda_sum['target_counts']['1']:,} defaulters vs {eda_sum['target_counts']['0']:,} non-defaulters). "
        f"A trivial majority-class classifier achieves 91.93% accuracy with 0% defaulter recall, proving accuracy invalid. "
        f"Severe multicollinearity was confirmed between <code>AMT_CREDIT</code> and <code>AMT_GOODS_PRICE</code> (r = {eda_sum['credit_goods_corr']:.4f}).",
        body,
    ))
    _add_figure(story, FIGURES_DIR / "phase2_target_imbalance.png", "Figure 2.1: TARGET class imbalance on the training split.", styles)
    _add_figure(story, FIGURES_DIR / "phase2_continuous_kde.png", "Figure 2.2: Continuous risk drivers by TARGET with Mann-Whitney U p-values.", styles)
    _add_figure(story, FIGURES_DIR / "phase2_categorical_default_rates.png", "Figure 2.3: Default rates and sample counts across categorical segments.", styles)
    _add_figure(story, FIGURES_DIR / "phase2_correlation_heatmap.png", "Figure 2.4: Correlation & multicollinearity heatmap.", styles)
    story.append(PageBreak())

    # --- Phase 3 ---
    story.append(Paragraph("Phase 3: Feature Engineering & Encoding Pipeline", h1))
    story.append(Paragraph(
        f"Engineered 11 domain features (CREDIT_INCOME_RATIO, ANNUITY_INCOME_RATIO, CREDIT_TERM, GOODS_CREDIT_RATIO, "
        f"INCOME_PER_PERSON, EMPLOYED_TO_AGE_RATIO, EXT_SOURCE_MEAN/STD/MIN/MAX, DOCUMENTS_COUNT). "
        f"Built a leak-free <code>ColumnTransformer</code> producing <b>{meta['total_encoded_features']}</b> features using "
        f"Median+RobustScaler (numerics), Mode+OneHotEncoder (low-cardinality categoricals), and in-fold 5-CV TargetEncoder (high-cardinality categoricals).",
        body,
    ))
    _add_figure(story, FIGURES_DIR / "phase3_domain_features.png", "Figure 3.1: Engineered domain feature correlations & EXT_SOURCE_MEAN KDE.", styles)

    # --- Phase 4 ---
    story.append(Paragraph("Phase 4: Binary Classification Modeling", h1))
    story.append(Paragraph(
        f"OLS Linear Regression produced out-of-range predictions (&lt;0 or &gt;1), heteroscedastic two-band residuals, and unbounded outlier sensitivity. "
        f"We tuned L2 Ridge (best C = {meta['best_c_ridge']}) and L1 Lasso (best C = {meta['best_c_lasso']}, zeroing out "
        f"{meta['lasso_zeroed_count']} / {meta['total_encoded_features']} predictors), alongside Balanced Ridge, Decision Tree, Random Forest, and HistGradientBoosting.",
        body,
    ))
    _add_figure(story, FIGURES_DIR / "phase4_ols_diagnostic.png", "Figure 4.1: OLS Linear Regression out-of-range predictions & heteroscedastic residuals.", styles)
    story.append(PageBreak())

    # --- Phase 5 ---
    story.append(Paragraph("Phase 5: Model Evaluation, Threshold Optimization & Explainability", h1))
    lb_rows = [list(lb_df.columns)] + [[str(x) for x in row] for row in lb_df.values]
    # Printable width = 7.10 inches; sized so no header word breaks mid-word
    lb_widths = [1.50 * inch, 1.02 * inch, 0.66 * inch, 0.68 * inch, 1.02 * inch, 1.00 * inch, 0.62 * inch, 0.60 * inch]
    story.append(_styled_table(lb_rows, col_widths=lb_widths, font_size=7.5, center_cols={1, 2, 3, 4, 5, 6, 7}))
    story.append(Spacer(1, 10))
    _add_figure(story, FIGURES_DIR / "phase5_combined_roc_pr_cal.png", "Figure 5.1: Combined ROC, Precision-Recall & Calibration curves (held-out test).", styles, width=6.6 * inch)
    _add_figure(story, FIGURES_DIR / "phase5_odds_ratios.png", "Figure 5.2: Top log-odds coefficients from winning Logistic Regression.", styles)
    _add_figure(story, FIGURES_DIR / "phase5_confusion_matrix.png", "Figure 5.3: Held-out test confusion matrix at validation-tuned threshold.", styles, width=4.2 * inch)

    or_top = pd.concat([or_df.head(5), or_df.tail(5)])
    or_rows = [["Feature", "Log-Odds (beta)", "Odds Ratio exp(beta)"]]
    for _, r in or_top.iterrows():
        or_rows.append([str(r["feature"]), f"{r['coef_beta']:.4f}", f"{r['odds_ratio']:.4f}"])
    story.append(KeepTogether([
        Paragraph("Top Risk-Increasing & Protective Odds Ratios (Winning Logistic Regression)", h2),
        _styled_table(or_rows, col_widths=[3.7 * inch, 1.7 * inch, 1.7 * inch], font_size=8.5, center_cols={1, 2}),
    ]))

    doc.build(story)
    print("Generated PDF report:", out_pdf)
    return out_pdf


if __name__ == "__main__":
    build_pdf()
