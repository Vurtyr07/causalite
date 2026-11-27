import pandas as pd
import streamlit as st

from src.ai.gemini_service import GeminiError, GeminiService
from src.causal.graph_builder import (
    add_edge,
    build_assumption_graph,
    graph_from_edges,
    remove_edge,
    validate_dag,
)
from src.data.preprocessing import eligible_numeric_columns
from src.data.summary import column_statistics
from src.utils.constants import (
    DATA_KEY,
    GRAPH_KEY,
    INCLUDE_IDENTIFIER_COLUMNS_KEY,
    SELECTED_OUTCOME_KEY,
)
from src.utils.session import reset_results, require_dataset, safe_page_link
from src.visualization.graph_visualizer import graph_figure

PROPOSAL_KEY = "graph_proposal"

st.set_page_config(page_title="Causal Graph", layout="wide")
st.title("Causal Graph")
require_dataset()

data = st.session_state[DATA_KEY]
nodes = eligible_numeric_columns(data, st.session_state[INCLUDE_IDENTIFIER_COLUMNS_KEY])
if len(nodes) < 2:
    st.error("At least two numeric (non-ID) columns are needed. See the Data page.")
    st.stop()


def _outcome_changed():
    st.session_state[GRAPH_KEY] = build_assumption_graph(
        nodes, st.session_state[SELECTED_OUTCOME_KEY]
    )
    st.session_state.pop(PROPOSAL_KEY, None)
    reset_results()


outcome = st.selectbox(
    "Outcome you want to predict (what-if target)",
    nodes,
    index=nodes.index(st.session_state[SELECTED_OUTCOME_KEY]),
    key=SELECTED_OUTCOME_KEY,
    on_change=_outcome_changed,
)
graph = st.session_state[GRAPH_KEY]

st.warning(
    "Arrows are **causal assumptions you are responsible for**, not facts found in "
    "the data. What-if answers are only as good as this graph. The starter graph "
    "assumes every variable affects the outcome and nothing affects anything else, "
    "which usually misses confounders (e.g. season driving both ad spend and sales)."
)

# --- Gemini suggestion ---------------------------------------------------------
with st.expander("Ask Gemini to propose the graph", expanded=True):
    service = GeminiService()
    context = st.text_area(
        "Describe the business (optional but helps a lot)",
        placeholder="e.g. Weekly sales of one product. Ad budgets are set by season. "
        "Price is set by the pricing team before the week starts.",
        key="graph_business_context",
    )
    if st.button("Propose graph with Gemini", disabled=not service.online):
        try:
            with st.spinner("Gemini is proposing causal links…"):
                st.session_state[PROPOSAL_KEY] = service.suggest_graph(
                    column_statistics(data, nodes), outcome, context
                )
        except (GeminiError, RuntimeError, ValueError) as error:
            st.error(str(error))
    if not service.online:
        st.caption("Gemini is not configured (set GEMINI_API_KEY). You can still edit the graph manually below.")

    proposal = st.session_state.get(PROPOSAL_KEY)
    if proposal:
        table = pd.DataFrame(proposal).rename(
            columns={"cause": "Cause", "effect": "Effect", "reason": "Gemini's reason"}
        )
        table.insert(0, "Keep", True)
        edited = st.data_editor(
            table,
            hide_index=True,
            width="stretch",
            disabled=["Cause", "Effect", "Gemini's reason"],
            key="proposal_editor",
        )
        chosen = [
            (row["Cause"], row["Effect"]) for _, row in edited.iterrows() if row["Keep"]
        ]
        left, right = st.columns(2)
        if left.button("Replace my graph with these edges"):
            new_graph, message = graph_from_edges(nodes, chosen)
            st.session_state[GRAPH_KEY] = new_graph
            reset_results()
            st.session_state.pop(PROPOSAL_KEY, None)
            st.toast(message)
            st.rerun()
        if right.button("Add these edges to my graph"):
            new_graph, message = graph_from_edges(
                nodes, [*graph.edges, *chosen]
            )
            st.session_state[GRAPH_KEY] = new_graph
            reset_results()
            st.session_state.pop(PROPOSAL_KEY, None)
            st.toast(message)
            st.rerun()
        st.caption("Review every arrow: remove any you do not believe before using it.")

# --- picture + manual editing --------------------------------------------------
valid, message = validate_dag(graph)
if valid:
    st.success(message)
else:
    st.error(message)
st.plotly_chart(graph_figure(graph, None, outcome), width="stretch")
st.caption("Red node: outcome.")

left, right = st.columns(2)
with left:
    source = st.selectbox("Cause", nodes, key="edge_source")
    target = st.selectbox("Effect", nodes, index=min(1, len(nodes) - 1), key="edge_target")
    if st.button("Add arrow"):
        new_graph, message = add_edge(graph, source, target)
        st.session_state[GRAPH_KEY] = new_graph
        reset_results()
        st.toast(message)
        st.rerun()
with right:
    if graph.edges:
        edge_options = [f"{a} -> {b}" for a, b in graph.edges]
        selected = st.selectbox("Existing arrow", edge_options)
        if st.button("Remove arrow"):
            a, b = selected.split(" -> ", maxsplit=1)
            st.session_state[GRAPH_KEY] = remove_edge(graph, a, b)
            reset_results()
            st.rerun()
if st.button("Reset to starter graph"):
    st.session_state[GRAPH_KEY] = build_assumption_graph(nodes, outcome)
    reset_results()
    st.rerun()

safe_page_link("pages/3_What_If.py", "Next: run what-if scenarios →")
