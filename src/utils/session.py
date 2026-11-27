import streamlit as st

from src.causal.graph_builder import build_assumption_graph
from src.data.preprocessing import eligible_numeric_columns
from src.utils.constants import (
    AI_EXPLANATION_KEY,
    CONFIDENCE_LEVEL_KEY,
    DATA_KEY,
    DATASET_NAME_KEY,
    DEFAULT_CONFIDENCE_LEVEL,
    GRAPH_KEY,
    INCLUDE_IDENTIFIER_COLUMNS_KEY,
    LOG_TRANSFORM_KEY,
    REFUTATION_REPORTS_KEY,
    SCENARIO_RESULTS_KEY,
    SELECTED_OUTCOME_KEY,
)


def reset_results() -> None:
    """Drop everything derived from the current graph/outcome."""
    st.session_state[SCENARIO_RESULTS_KEY] = []
    st.session_state[REFUTATION_REPORTS_KEY] = []
    st.session_state[AI_EXPLANATION_KEY] = None


def set_dataset(data, name: str) -> None:
    """Install a new dataset and reset every dependent piece of state."""
    st.session_state[DATA_KEY] = data
    st.session_state[DATASET_NAME_KEY] = name
    st.session_state[INCLUDE_IDENTIFIER_COLUMNS_KEY] = False
    st.session_state[SELECTED_OUTCOME_KEY] = None
    st.session_state[GRAPH_KEY] = None
    st.session_state[LOG_TRANSFORM_KEY] = []
    reset_results()


def init_state() -> None:
    """Make sure every key exists and the graph matches the dataset."""
    st.session_state.setdefault(DATA_KEY, None)
    st.session_state.setdefault(DATASET_NAME_KEY, None)
    st.session_state.setdefault(INCLUDE_IDENTIFIER_COLUMNS_KEY, False)
    st.session_state.setdefault(SELECTED_OUTCOME_KEY, None)
    st.session_state.setdefault(GRAPH_KEY, None)
    st.session_state.setdefault(LOG_TRANSFORM_KEY, [])
    st.session_state.setdefault(SCENARIO_RESULTS_KEY, [])
    st.session_state.setdefault(REFUTATION_REPORTS_KEY, [])
    st.session_state.setdefault(AI_EXPLANATION_KEY, None)
    st.session_state.setdefault(CONFIDENCE_LEVEL_KEY, DEFAULT_CONFIDENCE_LEVEL)

    data = st.session_state[DATA_KEY]
    if data is None:
        return
    numeric = eligible_numeric_columns(
        data, include_identifiers=st.session_state[INCLUDE_IDENTIFIER_COLUMNS_KEY]
    )
    if st.session_state[SELECTED_OUTCOME_KEY] not in numeric:
        st.session_state[SELECTED_OUTCOME_KEY] = numeric[-1] if numeric else None
    outcome = st.session_state[SELECTED_OUTCOME_KEY]
    graph = st.session_state[GRAPH_KEY]
    if outcome is not None and (graph is None or set(graph.nodes) != set(numeric)):
        st.session_state[GRAPH_KEY] = build_assumption_graph(numeric, outcome)
        reset_results()


def require_dataset() -> None:
    """Stop the page with a pointer to the Data page when nothing is loaded."""
    init_state()
    if st.session_state[DATA_KEY] is None:
        st.info("No dataset loaded yet. Open the **Data** page first.")
        safe_page_link("pages/1_Data.py", "Go to Data")
        st.stop()


def safe_page_link(path: str, label: str) -> None:
    """st.page_link that degrades to nothing when the page isn't registered."""
    try:
        st.page_link(path, label=label)
    except Exception:  # StreamlitPageNotFoundError when a page is run on its own
        pass
