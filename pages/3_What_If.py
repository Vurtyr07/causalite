import networkx as nx
import pandas as pd
import streamlit as st

from src.ai.gemini_service import GeminiError, GeminiService
from src.causal.inference_engine import estimate_dowhy_effect, estimate_linear_effect
from src.causal.refutation import run_refutation_suite
from src.data.preprocessing import eligible_numeric_columns
from src.data.summary import column_statistics
from src.scenarios.extrapolation import (
    extrapolation_report,
    style_extrapolation_report,
)
from src.scenarios.scenario_comparator import compare_scenarios
from src.scenarios.scenario_generator import generate_scenarios, simulate_scenario
from src.scenarios.sensitivity import graph_robustness, one_at_a_time_sensitivity
from src.utils.constants import (
    AI_EXPLANATION_KEY,
    BOOTSTRAP_COUNT_OPTIONS,
    CONFIDENCE_INTERVAL_PERCENTILES,
    CONFIDENCE_LEVEL_KEY,
    DATA_KEY,
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_CUSTOM_INTERVENTION_PERCENT,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SENSITIVITY_PCT,
    GRAPH_KEY,
    INCLUDE_IDENTIFIER_COLUMNS_KEY,
    LOG_TRANSFORM_KEY,
    MAX_SENSITIVITY_PCT,
    MIN_SENSITIVITY_PCT,
    REFUTATION_REPORTS_KEY,
    SCENARIO_RESULTS_KEY,
    SELECTED_OUTCOME_KEY,
)
from src.utils.session import require_dataset, safe_page_link
from src.visualization.charts import scenario_chart

PENDING_KEY = "wi_pending_ai"
VARS_KEY = "wi_vars"

st.set_page_config(page_title="What-If", layout="wide")
st.title("What-If Scenarios")
require_dataset()

data = st.session_state[DATA_KEY]
graph = st.session_state[GRAPH_KEY]
outcome = st.session_state[SELECTED_OUTCOME_KEY]
include_ids = st.session_state[INCLUDE_IDENTIFIER_COLUMNS_KEY]
numeric = eligible_numeric_columns(data, include_ids)
# Only variables with a directed path to the outcome can change it.
levers = [
    variable
    for variable in numeric
    if variable != outcome and nx.has_path(graph, variable, outcome)
]
if not levers:
    st.error(
        "No variable has an arrow leading to the outcome in the causal graph. "
        "Fix the graph on the previous page."
    )
    st.stop()

baseline = {column: float(data[column].mean()) for column in numeric}
stats = column_statistics(data, numeric)
service = GeminiService()

st.caption(
    f"Outcome: **{outcome}**. Levers (variables with a path to the outcome): "
    + ", ".join(levers)
)

# Apply a Gemini suggestion *before* the widgets that it fills are created.
pending = st.session_state.pop(PENDING_KEY, None)
if pending:
    st.session_state[VARS_KEY] = list(pending)
    for variable, value in pending.items():
        st.session_state[f"wi_mode_{variable}"] = "Exact value"
        st.session_state[f"wi_exact_{variable}"] = float(value)

# --- model options ---------------------------------------------------------------
with st.expander("Model options"):
    opt1, opt2, opt3 = st.columns(3)
    confidence = opt1.selectbox(
        "Interval confidence (%)",
        list(CONFIDENCE_INTERVAL_PERCENTILES),
        index=list(CONFIDENCE_INTERVAL_PERCENTILES).index(
            st.session_state[CONFIDENCE_LEVEL_KEY]
        ),
    )
    st.session_state[CONFIDENCE_LEVEL_KEY] = confidence
    n_bootstrap = opt2.selectbox(
        "Bootstrap refits (more = steadier intervals, slower)",
        BOOTSTRAP_COUNT_OPTIONS,
        index=BOOTSTRAP_COUNT_OPTIONS.index(DEFAULT_BOOTSTRAP_COUNT),
    )
    loggable = [v for v in levers if float(data[v].min()) > -1]
    log_vars = opt3.multiselect(
        "Diminishing returns (log-scale) for",
        loggable,
        default=[v for v in st.session_state[LOG_TRANSFORM_KEY] if v in loggable],
        help="Models the effect of a lever as log(1 + x) instead of a straight line: "
        "typical for ad spend, where each extra unit helps less.",
    )
    st.session_state[LOG_TRANSFORM_KEY] = log_vars
transformations = {variable: "log1p" for variable in log_vars}

# --- describe in words (Gemini) -------------------------------------------------------
st.subheader("1. Describe the change")
ask_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
request = ask_col.text_input(
    "In plain words (Gemini turns it into numbers)",
    placeholder="e.g. What if we raise TV spend by 25% and cut price by 5%?",
    key="wi_request",
    disabled=not service.online,
)
if button_col.button("Translate", disabled=not service.online or not request.strip()):
    try:
        with st.spinner("Gemini is reading your request…"):
            suggestion = service.extract_interventions(
                request, levers, baseline, column_stats=stats
            )
    except (GeminiError, RuntimeError, ValueError) as error:
        st.error(str(error))
    else:
        st.session_state[PENDING_KEY] = suggestion
        st.rerun()
if not service.online:
    st.caption(
        "Gemini is not configured (set GEMINI_API_KEY), so use the manual controls."
    )

# --- manual controls ---------------------------------------------------------------------
st.session_state.setdefault(VARS_KEY, levers[:1])
st.session_state[VARS_KEY] = [v for v in st.session_state[VARS_KEY] if v in levers]
chosen = st.multiselect("Variables to change", levers, key=VARS_KEY)
interventions: dict[str, float] = {}
for variable in chosen:
    low, high, mean = stats[variable]["min"], stats[variable]["max"], stats[variable]["mean"]
    mode_col, value_col, info_col = st.columns([1.4, 1.4, 2.2], vertical_alignment="center")
    mode_key, exact_key, pct_key = (
        f"wi_mode_{variable}", f"wi_exact_{variable}", f"wi_pct_{variable}"
    )
    st.session_state.setdefault(mode_key, "% change from average")
    st.session_state.setdefault(exact_key, baseline[variable])
    st.session_state.setdefault(pct_key, float(DEFAULT_CUSTOM_INTERVENTION_PERCENT))
    mode = mode_col.radio(
        variable, ["% change from average", "Exact value"], key=mode_key
    )
    if mode == "Exact value":
        value = value_col.number_input("Value", format="%.4f", key=exact_key)
    else:
        percent = value_col.number_input("Change (%)", step=5.0, key=pct_key)
        value = baseline[variable] * (1 + percent / 100)
    interventions[variable] = float(value)
    info_col.caption(
        f"Average {mean:,.4g} · observed range {low:,.4g} to {high:,.4g} · "
        f"**will be set to {value:,.4g}**"
    )

name = st.text_input("Scenario name", value="My scenario")
run_col, quick_col = st.columns(2)
run_clicked = run_col.button("Run what-if", type="primary", disabled=not interventions)
quick_clicked = quick_col.button(
    "Run Conservative / Moderate / Aggressive for these variables",
    disabled=not chosen,
)


def _store(new_scenarios):
    replaced = {scenario.name for scenario in new_scenarios}
    kept = [s for s in st.session_state[SCENARIO_RESULTS_KEY] if s.name not in replaced]
    st.session_state[SCENARIO_RESULTS_KEY] = [*kept, *new_scenarios]
    st.session_state[AI_EXPLANATION_KEY] = None


common = dict(
    graph=graph,
    n_bootstrap=n_bootstrap,
    confidence_level=confidence,
    include_identifiers=include_ids,
    transformations=transformations,
    seed=DEFAULT_RANDOM_SEED,
)
if run_clicked or quick_clicked:
    try:
        with st.spinner("Simulating…"):
            if run_clicked:
                _store(
                    [
                        simulate_scenario(
                            data, outcome, interventions, name=name.strip() or "My scenario", **common
                        )
                    ]
                )
            else:
                _store(generate_scenarios(data, outcome, chosen, **common))
    except (ValueError, RuntimeError) as error:
        st.error(f"The simulation could not be completed: {error}")

# --- results ---------------------------------------------------------------------------------
scenarios = st.session_state[SCENARIO_RESULTS_KEY]
if scenarios:
    st.subheader("2. Results")
    latest = scenarios[-1]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Baseline {outcome}", f"{latest.baseline_mean:,.4g}")
    m2.metric(
        f"{outcome} under “{latest.name}”",
        f"{latest.intervention_mean:,.4g}",
        f"{latest.absolute_change:+,.4g} ({latest.percentage_change:+.1f}%)",
    )
    if latest.effect_ci_lower is not None:
        m3.metric(
            f"{latest.confidence_level}% interval for the change",
            f"{latest.effect_ci_lower:,.4g} to {latest.effect_ci_upper:,.4g}",
            help="Percentile interval of the effect across bootstrap refits of the model.",
        )
    st.caption(
        f"{latest.model_description}. Simulation interval for individual outcomes: "
        f"{latest.lower_interval:,.4g} to {latest.upper_interval:,.4g}."
    )
    st.info(latest.assumptions)

    try:
        report = extrapolation_report(data, latest.interventions)
    except ValueError:
        report = pd.DataFrame()
    if not report.empty:
        st.markdown("**Is this change inside what the data has actually seen?**")
        st.dataframe(style_extrapolation_report(report), hide_index=True, width="stretch")
        if report["Extrapolation status"].str.startswith("Extrapolation").any():
            st.warning(
                "This scenario goes beyond the observed range. The model is only "
                "evidence inside that range; treat the result as a guess."
            )

    comparison = compare_scenarios(scenarios)
    if len(scenarios) > 1:
        st.plotly_chart(scenario_chart(comparison), width="stretch")
    st.dataframe(comparison, hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.download_button(
        "Download scenarios (CSV)",
        comparison.to_csv(index=False).encode("utf-8"),
        file_name="whatif_scenarios.csv",
        mime="text/csv",
    )
    if right.button("Clear all scenarios"):
        st.session_state[SCENARIO_RESULTS_KEY] = []
        st.session_state[AI_EXPLANATION_KEY] = None
        st.rerun()

    # --- checks ---------------------------------------------------------------------------
    st.subheader("3. How far can you trust this?")
    tabs = st.tabs(
        ["Graph robustness", "Sensitivity", "Refutation tests", "DoWhy cross-check"]
    )
    with tabs[0]:
        st.caption(
            "Re-runs the scenario after adding, removing or reversing single arrows. "
            "A wide spread means the answer depends heavily on your graph."
        )
        if st.button("Run graph robustness"):
            try:
                with st.spinner("Re-fitting under graph variations…"):
                    result = graph_robustness(
                        data, graph, outcome, latest.interventions, seed=DEFAULT_RANDOM_SEED
                    )
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.metric(
                    "Effect range across graph variations",
                    f"{result.effect_minimum:,.4g} to {result.effect_maximum:,.4g}",
                    f"original {result.original_effect:,.4g}",
                    delta_color="off",
                )
                st.dataframe(result.modifications, hide_index=True, width="stretch")
                if not result.rejected_changes.empty:
                    with st.expander("Changes skipped (invalid or no effect)"):
                        st.dataframe(result.rejected_changes, hide_index=True, width="stretch")
    with tabs[1]:
        pct = st.slider(
            "Nudge each lever by ±%",
            MIN_SENSITIVITY_PCT,
            MAX_SENSITIVITY_PCT,
            DEFAULT_SENSITIVITY_PCT,
        )
        if st.button("Run sensitivity"):
            try:
                st.dataframe(
                    one_at_a_time_sensitivity(
                        data, graph, outcome, latest.interventions, pct=pct, seed=DEFAULT_RANDOM_SEED
                    ),
                    hide_index=True,
                    width="stretch",
                )
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
    with tabs[2]:
        st.caption(
            "Placebo, random-common-cause and data-subset tests of the adjusted "
            "linear estimate. Passing does not prove causality."
        )
        treatment = st.selectbox("Treatment", list(latest.interventions), key="refute_treatment")
        controls_all = [v for v in numeric if v not in {treatment, outcome}]
        shared = nx.ancestors(graph, treatment) & nx.ancestors(graph, outcome)
        controls = st.multiselect(
            "Adjustment controls (common causes of treatment and outcome)",
            controls_all,
            default=[v for v in controls_all if v in shared],
            key=f"refute_controls_{treatment}",
        )
        if st.button("Run refutation tests"):
            try:
                with st.spinner("Running refutation tests…"):
                    st.session_state[REFUTATION_REPORTS_KEY] = run_refutation_suite(
                        data, treatment, outcome, controls=controls,
                        seed=DEFAULT_RANDOM_SEED, include_identifiers=include_ids,
                    )
                    st.session_state[AI_EXPLANATION_KEY] = None
            except ValueError as error:
                st.error(str(error))
        reports = st.session_state[REFUTATION_REPORTS_KEY]
        if reports:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Test": r.test_name,
                            "Passed": r.passed,
                            "Statistic": r.statistic,
                            "Threshold": r.threshold,
                            "Interpretation": r.interpretation,
                        }
                        for r in reports
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
    with tabs[3]:
        st.caption(
            "Independent estimate of the per-unit effect using DoWhy's backdoor "
            "adjustment on your graph, compared with plain regression."
        )
        dw_treatment = st.selectbox("Treatment", list(latest.interventions), key="dowhy_treatment")
        if st.button("Estimate with DoWhy"):
            try:
                with st.spinner("Running DoWhy…"):
                    estimate = estimate_dowhy_effect(
                        data, graph, dw_treatment, outcome, include_identifiers=include_ids
                    )
                    adjusted = [
                        v for v in numeric
                        if v in nx.ancestors(graph, dw_treatment) & nx.ancestors(graph, outcome)
                    ]
                    plain = estimate_linear_effect(
                        data, dw_treatment, outcome, controls=adjusted,
                        include_identifiers=include_ids,
                    )
            except Exception as error:  # DoWhy raises many exception types
                st.error(f"DoWhy could not complete: {error}")
            else:
                a, b = st.columns(2)
                a.metric(f"DoWhy: effect of +1 {dw_treatment} on {outcome}", f"{estimate.estimate:,.4g}")
                b.metric(
                    "Regression with the same controls",
                    f"{plain.estimate:,.4g}",
                    f"{plain.lower_ci:,.4g} to {plain.upper_ci:,.4g}",
                    delta_color="off",
                )
                st.caption(estimate.limitations)
                with st.expander("Identified estimand"):
                    st.code(estimate.estimand)

    safe_page_link("pages/4_Compare_and_Ask_Gemini.py", "Next: compare scenarios and ask Gemini →")
else:
    st.info("Set your change above, then press **Run what-if**.")
