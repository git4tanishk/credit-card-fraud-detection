from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import FEATURE_COLS, SAMPLE_PATH, TARGET_COL, TOP_PCA_COLS
from src.predict import load_artifacts, score_transactions

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

EDITABLE_COLS = ["Amount", "Time"] + TOP_PCA_COLS


@st.cache_resource
def get_artifacts():
    return load_artifacts()


def load_sample_data() -> pd.DataFrame | None:
    path = Path(SAMPLE_PATH)
    return pd.read_csv(path) if path.exists() else None


def init_single_tx_state() -> None:
    if "tx_row" not in st.session_state:
        st.session_state["tx_row"] = {col: 0.0 for col in FEATURE_COLS}
        st.session_state["tx_actual_class"] = None
        for col in EDITABLE_COLS:
            st.session_state[f"input_{col}"] = 0.0


def apply_sample_preset(sample_df: pd.DataFrame, target_class: int) -> None:
    subset = sample_df[sample_df[TARGET_COL] == target_class].reset_index(drop=True)
    cursor_key = f"sample_cursor_{target_class}"
    idx = st.session_state.get(cursor_key, 0) % len(subset)
    st.session_state[cursor_key] = idx + 1

    row = subset.iloc[idx]
    st.session_state["tx_row"] = {col: float(row[col]) for col in FEATURE_COLS}
    st.session_state["tx_actual_class"] = int(row[TARGET_COL])
    for col in EDITABLE_COLS:
        st.session_state[f"input_{col}"] = float(row[col])


def render_single_transaction_tab(pipeline, sample_df: pd.DataFrame | None, threshold: float) -> None:
    init_single_tx_state()
    st.subheader("Single Transaction Check")

    col_legit, col_fraud, _ = st.columns([1, 1, 3])
    if sample_df is not None:
        if col_legit.button("Load Legitimate Sample", use_container_width=True):
            apply_sample_preset(sample_df, 0)
        if col_fraud.button("Load Fraudulent Sample", use_container_width=True):
            apply_sample_preset(sample_df, 1)
    else:
        st.info("Sample dataset not found. Run training first to populate preset samples.")

    left, right = st.columns([2, 1])
    with left:
        st.markdown("**Editable Transaction Features**")
        input_cols = st.columns(2)
        updated_values = dict(st.session_state["tx_row"])
        for i, col in enumerate(EDITABLE_COLS):
            with input_cols[i % 2]:
                updated_values[col] = st.number_input(
                    col, key=f"input_{col}", format="%.4f"
                )

    tx_df = pd.DataFrame([updated_values], columns=FEATURE_COLS)
    probs, preds = score_transactions(tx_df, pipeline, threshold=threshold)
    prob_pct = float(probs[0]) * 100
    is_fraud = int(preds[0]) == 1

    with right:
        st.markdown("**Prediction Result**")
        st.metric("Fraud Probability", f"{prob_pct:.2f}%")
        status_label = "Flagged as Fraud" if is_fraud else "Legitimate"
        if is_fraud:
            st.error(f"Risk Status: {status_label}")
        else:
            st.success(f"Risk Status: {status_label}")

        actual = st.session_state["tx_actual_class"]
        if actual is not None:
            actual_label = "Fraudulent (1)" if actual == 1 else "Legitimate (0)"
            st.caption(f"Ground-Truth Label (Sample Data): {actual_label}")


def render_batch_scoring_tab(pipeline, sample_df: pd.DataFrame | None, threshold: float) -> None:
    st.subheader("Batch CSV Scoring")
    uploaded = st.file_uploader("Upload CSV with transaction features", type=["csv"])

    if uploaded is not None:
        st.session_state["batch_df"] = pd.read_csv(uploaded)
        st.session_state["batch_source"] = uploaded.name
    elif sample_df is not None and st.button("Run on Sample Test Batch"):
        st.session_state["batch_df"] = sample_df.copy()
        st.session_state["batch_source"] = SAMPLE_PATH

    batch_df = st.session_state.get("batch_df")
    if batch_df is None:
        st.caption("Upload a CSV file or run on the 25-row sample test batch.")
        return

    try:
        probs, preds = score_transactions(batch_df, pipeline, threshold=threshold)
    except ValueError as exc:
        st.error(str(exc))
        return

    scored_df = batch_df.copy()
    scored_df["Fraud_Probability"] = (probs * 100).round(2)
    scored_df["Predicted_Class"] = preds

    total_checked = len(scored_df)
    flagged_df = scored_df[scored_df["Predicted_Class"] == 1]
    flagged_count = len(flagged_df)
    flagged_rate = (flagged_count / total_checked * 100) if total_checked else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Checked", f"{total_checked:,}")
    m2.metric("Flagged Count", f"{flagged_count:,}")
    m3.metric("Flagged Rate", f"{flagged_rate:.2f}%")

    st.markdown(f"**Flagged Transactions** (Source: `{st.session_state.get('batch_source', '')}`)")
    if flagged_count > 0:
        st.dataframe(flagged_df, use_container_width=True)
    else:
        st.info("No transactions exceeded the current classification threshold.")

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored CSV",
        data=csv_bytes,
        file_name="scored_transactions.csv",
        mime="text/csv",
    )


def render_evaluation_tab(metrics: dict) -> None:
    st.subheader("Model Evaluation")
    st.caption(
        f"Test split: {metrics['test_rows']:,} transactions "
        f"({metrics['test_fraud_rows']} fraudulent). "
        f"Selected production model: {metrics['best_model']}."
    )

    rows = []
    for model_name, vals in metrics["models"].items():
        rows.append(
            {
                "Model": model_name,
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1-Score": vals["f1_score"],
                "ROC-AUC": vals["roc_auc"],
                "PR-AUC": vals["pr_auc"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("**Test-Set Confusion Matrices**")
    cols = st.columns(len(metrics["models"]))
    for col, (model_name, vals) in zip(cols, metrics["models"].items()):
        cm_df = pd.DataFrame(
            vals["confusion_matrix"],
            index=["Actual: Legitimate (0)", "Actual: Fraud (1)"],
            columns=["Predicted: Legitimate (0)", "Predicted: Fraud (1)"],
        )
        with col:
            st.markdown(f"**{model_name}**")
            st.dataframe(cm_df, use_container_width=True)


def main() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Credit Card Fraud Detection")
    st.caption("Imbalanced classification pipeline evaluated on holdout test transactions.")

    try:
        pipeline, metrics = get_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    sample_df = load_sample_data()

    with st.sidebar:
        st.header("Inference Settings")
        threshold = st.slider(
            "Fraud Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        st.caption(
            "Lower thresholds catch more fraud (higher Recall) at the cost of "
            "more false positives (lower Precision)."
        )

    tab_single, tab_batch, tab_eval = st.tabs(
        ["Single Transaction Check", "Batch CSV Scoring", "Model Evaluation"]
    )
    with tab_single:
        render_single_transaction_tab(pipeline, sample_df, threshold)
    with tab_batch:
        render_batch_scoring_tab(pipeline, sample_df, threshold)
    with tab_eval:
        render_evaluation_tab(metrics)


if __name__ == "__main__":
    main()
