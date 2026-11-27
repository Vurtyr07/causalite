import streamlit as st

from src.ai.gemini_service import GeminiError, GeminiService, build_context
from src.decision.decision_engine import recommend_scenario
from src.scenarios.extrapolation import is_scenario_extrapolated
from src.scenarios.scenario_comparator import compare_scenarios
from src.utils.constants import (
    AI_EXPLANATION_KEY,
    CONFIDENCE_LEVEL_KEY,
    DATA_KEY,
    GRAPH_KEY,
    REFUTATION_REPORTS_KEY,
    SCENARIO_RESULTS_KEY,
    SELECTED_OUTCOME_KEY,
)
from src.utils.session import require_dataset, safe_page_link
from src.visualization.charts import scenario_chart

PRIORITIES = [
    "Maximize outcome",
    "Minimize intervention magnitude",
    "Balance outcome gain and intervention magnitude",
]

st.set_page_config(page_title="Compare & Ask Gemini", layout="wide")
st.title("Compare Scenarios & Ask Gemini")
require_dataset()

data = st.session_state[DATA_KEY]
graph = st.session_state[GRAPH_KEY]
outcome = st.session_state[SELECTED_OUTCOME_KEY]
scenarios = st.session_state[SCENARIO_RESULTS_KEY]
if not scenarios:
    st.info("Run at least one scenario first.")
    safe_page_link("pages/3_What_If.py", "Go to What-If →")
    st.stop()

comparison = compare_scenarios(scenarios)
st.plotly_chart(scenario_chart(comparison), width="stretch")
st.dataframe(comparison, hide_index=True, width="stretch")

# --- rule-based pick ----------------------------------------------------------------
st.subheader("Rule-based recommendation")
left, right = st.columns([2, 1])
priority = left.selectbox("Priority", PRIORITIES)
include_extrapolated = right.checkbox(
    "Allow scenarios outside the observed data range", value=False
)
decision = recommend_scenario(scenarios, priority, data, include_extrapolated)
st.success(f"**{decision.recommended}** — {decision.rationale}")

# --- Gemini ------------------------------------------------------------------------------
st.subheader("Ask Gemini")
service = GeminiService()
if not service.online:
    st.info(
        "Gemini is not configured (set GEMINI_API_KEY). A calculated summary is "
        "shown instead of an AI explanation."
    )


def _context() -> str:
    return build_context(
        dataset_columns=list(graph.nodes),
        baseline_values={
            column: float(data[column].mean()) for column in graph.nodes
        },
        calculated_scenarios=[
            {
                "scenario": s.name,
                "estimate_type": "Causal simulation",
                "outcome": s.outcome,
                "baseline_outcome": s.baseline_mean,
                "intervention_outcome": s.intervention_mean,
                "absolute_change": s.absolute_change,
                "percentage_change": s.percentage_change,
                "lower_interval": s.lower_interval,
                "upper_interval": s.upper_interval,
                "effect_ci_lower": s.effect_ci_lower,
                "effect_ci_upper": s.effect_ci_upper,
                "intervention_magnitude": s.intervention_magnitude,
                "interventions": s.interventions,
                "extrapolation": (
                    "outside the observed data range"
                    if is_scenario_extrapolated(s, data)
                    else "inside the observed data range"
                ),
            }
            for s in scenarios
        ],
        graph_edges=list(graph.edges),
        assumptions=[
            "Effects come from a linear structural model fitted under the "
            "user-declared causal graph.",
            "Results assume no unmeasured confounding.",
        ],
        outcome=outcome,
        confidence_level=st.session_state[CONFIDENCE_LEVEL_KEY],
        validation_checks=[
            {"test": r.test_name, "passed": r.passed}
            for r in st.session_state[REFUTATION_REPORTS_KEY]
        ],
    )


question = st.text_input(
    "Ask about these results (optional)",
    placeholder="e.g. Which scenario is safest to try first, and why?",
)
explain_col, recommend_col = st.columns(2)
if explain_col.button("Explain" if not question.strip() else "Answer my question", type="primary"):
    try:
        with st.spinner("Asking Gemini…"):
            st.session_state[AI_EXPLANATION_KEY] = service.explain(
                _context(), question.strip() or None
            )
    except (GeminiError, RuntimeError, ValueError) as error:
        st.error(str(error))
        st.session_state[AI_EXPLANATION_KEY] = None
if recommend_col.button("Get Gemini's recommendation", disabled=not service.online):
    eligible = [
        s.name
        for s in scenarios
        if include_extrapolated or not is_scenario_extrapolated(s, data)
    ]
    if not eligible:
        st.warning("Every scenario is outside the observed range; nothing to recommend.")
    else:
        try:
            with st.spinner("Asking Gemini…"):
                name, rationale = service.recommend(_context(), eligible, priority)
        except (GeminiError, RuntimeError, ValueError) as error:
            st.error(str(error))
        else:
            st.markdown(f"**Gemini recommends: {name}**")
            st.write(rationale)
            if name != decision.recommended:
                st.caption(
                    f"The rule-based pick above is {decision.recommended}; the two "
                    "can differ because Gemini weighs uncertainty and context."
                )

explanation = st.session_state[AI_EXPLANATION_KEY]
if explanation:
    st.markdown(explanation)
    if service.last_model_used:
        st.caption(f"Written by {service.last_model_used}. Numbers are checked against the calculated results.")
st.caption(
    "Gemini only ever receives column names, averages and the calculated scenario "
    "results, never your rows. Its statements are assumption-dependent estimates."
)
