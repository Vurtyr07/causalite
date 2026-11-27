import numpy as np
import pytest
import statsmodels.api as sm

from src.causal.graph_builder import (
    add_edge,
    build_assumption_graph,
    build_dag,
    validate_dag,
)
from src.causal.inference_engine import estimate_linear_effect
from src.causal.validation import validate_numeric_intervention
from tests.synthetic import (
    TRUE_COEFFICIENTS,
    generate_synthetic_data,
)


def test_valid_dag():
    graph = build_dag(
        ["A", "B"],
        [("A", "B")],
    )
    valid, _ = validate_dag(graph)
    assert valid


def test_cycle_rejected():
    graph = build_dag(["A", "B"], [("A", "B")])
    graph, message = add_edge(graph, "B", "A")
    assert "Edge added" not in message
    valid, _ = validate_dag(graph)
    assert valid


def test_assumption_graph_connects_numeric_variables_to_outcome():
    graph = build_assumption_graph(
        ["TV", "Radio", "Newspaper", "Sales"],
        "Sales",
    )
    assert set(graph.nodes) == {"TV", "Radio", "Newspaper", "Sales"}
    assert set(graph.edges) == {
        ("TV", "Sales"),
        ("Radio", "Sales"),
        ("Newspaper", "Sales"),
    }
    assert validate_dag(graph)[0]


def test_edge_rejects_unknown_nodes():
    graph = build_dag(["A", "B"], [])
    updated, message = add_edge(graph, "Missing", "B")
    assert updated is graph
    assert "available variables" in message


def test_linear_effect_estimation_is_close_to_ground_truth():
    data = generate_synthetic_data(rows=4000, seed=42)
    estimate = estimate_linear_effect(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["Radio", "Seasonality", "Price"],
    )
    assert abs(estimate.estimate - 0.04) < 0.02


def test_linear_effect_uses_statsmodels_ols_and_seeded_placebo_permutations():
    data = generate_synthetic_data(rows=2000, seed=42)
    estimate = estimate_linear_effect(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["Seasonality"],
        seed=42,
    )
    expected = sm.OLS(
        data["Sales"],
        sm.add_constant(data[["TV", "Seasonality"]], has_constant="add"),
    ).fit()

    assert estimate.estimate == pytest.approx(expected.params["TV"], abs=1e-8)
    assert estimate.standard_error == pytest.approx(expected.bse["TV"], abs=1e-8)
    assert estimate.lower_ci == pytest.approx(
        expected.conf_int().loc["TV", 0],
        abs=1e-8,
    )
    assert estimate.upper_ci == pytest.approx(
        expected.conf_int().loc["TV", 1],
        abs=1e-8,
    )
    assert estimate.p_value == pytest.approx(expected.pvalues["TV"], abs=1e-8)
    assert estimate.lower_ci <= TRUE_COEFFICIENTS["sales_from_tv"] <= estimate.upper_ci
    assert estimate.upper_ci - estimate.lower_ci < 0.05
    assert estimate.placebo_p_value < 0.05
    assert estimate.refutation_passed
    assert estimate.placebo_mean == estimate.refutation_estimate
    assert estimate.placebo_std > 0
    assert estimate.placebo_p_value * 201 == pytest.approx(
        round(estimate.placebo_p_value * 201)
    )
    repeated = estimate_linear_effect(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["Seasonality"],
        seed=42,
    )
    assert repeated.placebo_mean == estimate.placebo_mean
    assert repeated.placebo_std == estimate.placebo_std
    assert repeated.placebo_p_value == estimate.placebo_p_value


def test_omitting_seasonality_control_leaves_material_confounding_bias():
    data = generate_synthetic_data(rows=2000, seed=42)
    estimate = estimate_linear_effect(
        data,
        treatment="TV",
        outcome="Sales",
        seed=42,
    )

    assert (
        abs(estimate.estimate - TRUE_COEFFICIENTS["sales_from_tv"]) > 0.05
    )


def test_pure_noise_treatment_is_not_significant():
    data = generate_synthetic_data(rows=2000, seed=42)
    data["noise_treatment"] = np.random.default_rng(99).normal(
        size=len(data)
    )
    estimate = estimate_linear_effect(
        data,
        treatment="noise_treatment",
        outcome="Sales",
        controls=["Seasonality"],
        seed=42,
    )

    assert estimate.p_value > 0.05
    assert estimate.placebo_p_value > 0.05
    assert not estimate.refutation_passed


def test_invalid_intervention_rejected():
    data = generate_synthetic_data(rows=500, seed=42)
    valid, _ = validate_numeric_intervention(data, "Missing", 10)
    assert not valid


def test_identifier_intervention_requires_explicit_override():
    data = generate_synthetic_data(rows=500, seed=42)
    data["student_id"] = range(len(data))

    valid, message = validate_numeric_intervention(data, "student_id", 5)
    assert not valid
    assert "excluded as a likely identifier" in message

    valid, _ = validate_numeric_intervention(
        data,
        "student_id",
        5,
        include_identifiers=True,
    )
    assert valid


def test_linear_effect_excludes_identifier_treatment_by_default():
    data = generate_synthetic_data(rows=500, seed=42)
    data["student_id"] = range(len(data))

    with pytest.raises(ValueError, match="excluded as an identifier"):
        estimate_linear_effect(
            data,
            treatment="student_id",
            outcome="Sales",
        )


def test_linear_effect_excludes_identifier_controls_by_default():
    data = generate_synthetic_data(rows=500, seed=43)
    data["student_id"] = range(len(data))

    with pytest.raises(ValueError, match="Identifier controls are excluded"):
        estimate_linear_effect(
            data,
            treatment="TV",
            outcome="Sales",
            controls=["student_id"],
        )

    estimate = estimate_linear_effect(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["student_id"],
        include_identifiers=True,
    )
    assert estimate.treatment == "TV"
