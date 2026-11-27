import pandas as pd
import streamlit as st

from src.data.loader import available_sample_files, load_sample_csv, load_table
from src.data.preprocessing import (
    clean_dataset,
    detect_identifier_columns,
    eligible_numeric_columns,
    identifier_summary,
    summarize_missing_values,
)
from src.utils.constants import (
    DATA_KEY,
    DATASET_NAME_KEY,
    INCLUDE_IDENTIFIER_COLUMNS_KEY,
    MIN_CAUSAL_ROWS,
)
from src.utils.session import init_state, reset_results, set_dataset, safe_page_link
from src.visualization.charts import correlation_chart

st.set_page_config(page_title="Data", layout="wide")
init_state()
st.title("Data")
st.write(
    "Load a tabular business dataset (one row per week, store, order, customer…). "
    "Only column names and summary statistics are ever sent to Gemini, never "
    "your rows."
)

upload_tab, sample_tab = st.tabs(["Upload your file", "Try a sample"])
with upload_tab:
    uploaded = st.file_uploader("CSV or Excel (.xlsx), up to 20 MB", type=["csv", "xlsx"])
    if uploaded is not None and st.button("Use this file", type="primary"):
        try:
            set_dataset(load_table(uploaded), uploaded.name)
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()
with sample_tab:
    samples = available_sample_files()
    if samples:
        choice = st.selectbox("Sample dataset", [path.name for path in samples])
        if st.button("Load sample"):
            set_dataset(load_sample_csv(choice), choice)
            st.rerun()
    else:
        st.caption("No sample files found in data/sample/.")

data = st.session_state[DATA_KEY]
if data is None:
    st.info("Upload a file or load a sample to begin.")
    st.stop()

st.success(f"**{st.session_state[DATASET_NAME_KEY]}** — {len(data):,} rows × {len(data.columns)} columns")

# --- cleaning ---------------------------------------------------------------
missing = summarize_missing_values(data)
if missing["missing_count"].sum() > 0:
    st.subheader("Missing values")
    st.dataframe(missing[missing["missing_count"] > 0], width="stretch")
    strategy = st.radio(
        "How should missing values be handled?",
        ["median", "mean", "drop"],
        format_func={
            "median": "Fill numbers with the median, text with 'Unknown'",
            "mean": "Fill numbers with the mean, text with 'Unknown'",
            "drop": "Drop rows with missing numbers",
        }.get,
        horizontal=True,
    )
    if st.button("Apply cleaning"):
        try:
            cleaned, _ = clean_dataset(data, strategy)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state[DATA_KEY] = cleaned
            reset_results()
            st.rerun()

# --- identifiers ------------------------------------------------------------
identifiers = detect_identifier_columns(data)
if identifiers:
    st.subheader("Likely ID columns (excluded from causal analysis)")
    st.dataframe(identifier_summary(data), hide_index=True, width="stretch")
    include = st.checkbox(
        "Include them anyway (rarely a good idea: IDs create spurious relationships)",
        key=INCLUDE_IDENTIFIER_COLUMNS_KEY,
        on_change=reset_results,
    )

numeric = eligible_numeric_columns(
    data, st.session_state.get(INCLUDE_IDENTIFIER_COLUMNS_KEY, False)
)
text_columns = [column for column in data.columns if column not in numeric]
if len(numeric) < 2:
    st.error("At least two numeric (non-ID) columns are needed for what-if analysis.")
if len(data.dropna(subset=numeric)) < MIN_CAUSAL_ROWS:
    st.warning(
        f"Fewer than {MIN_CAUSAL_ROWS} complete rows are available; estimates "
        "will be refused or unreliable."
    )
if text_columns:
    st.caption(
        "Not used in what-if modelling (non-numeric): " + ", ".join(text_columns)
        + ". Encode categories as 0/1 numeric columns if they matter."
    )

st.subheader("Preview")
st.dataframe(data.head(50), width="stretch")
with st.expander("Descriptive statistics"):
    st.dataframe(data[numeric].describe().T, width="stretch")
with st.expander("Correlation matrix (association, not causation)"):
    st.plotly_chart(
        correlation_chart(data, st.session_state.get(INCLUDE_IDENTIFIER_COLUMNS_KEY, False)),
        width="stretch",
    )
safe_page_link("pages/2_Causal_Graph.py", "Next: build the causal graph →")
