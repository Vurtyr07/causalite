import pytest

from src.causal.graph_builder import build_assumption_graph, build_dag
from tests.synthetic import DEFAULT_SYNTHETIC_DAG
from src.ai.response_parser import parse_json_object, validate_interventions
from src.scenarios.scenario_comparator import compare_scenarios
from src.scenarios.scenario_generator import generate_scenarios, simulate_scenario
from tests.synthetic import generate_synthetic_data
from src.visualization.charts import scenario_chart


def test_scenario_generation():
    data = generate_synthetic_data(rows=500, seed=42)
    scenarios = generate_scenarios(data, "Sales", "TV")
    assert [item.name for item in scenarios] == [
        "Conservative",
        "Moderate",
        "Aggressive",
    ]


def test_scenario_comparison_shape():
    data = generate_synthetic_data(rows=500, seed=42)
    scenarios = generate_scenarios(data, "Sales", "TV")
    comparison = compare_scenarios(scenarios)
    assert len(comparison) == 3
    assert "Percentage Change" in comparison.columns


def test_baseline_and_scenario_comparison_include_intervention_values():
    data = generate_synthetic_data(rows=500, seed=21)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    baseline = simulate_scenario(
        data, "Sales", graph=graph
    )
    changed = simulate_scenario(
        data,
        "Sales",
        {"TV": float(data["TV"].mean()) + 20},
        name="Custom",
        graph=graph,
    )
    comparison = compare_scenarios([baseline, changed])
    assert comparison["Scenario"].tolist() == ["Baseline", "Custom"]
    assert "TV" in comparison.columns
    assert "Predicted Sales" in comparison.columns
    assert comparison.loc[0, "Change %"] == pytest.approx(0)
    assert comparison.loc[1, "TV"] == pytest.approx(data["TV"].mean() + 20)
    figure = scenario_chart(comparison)
    assert list(figure.data[0].y) == comparison["Predicted Sales"].tolist()


def test_scenario_generation_preserves_bootstrap_uncertainty():
    data = generate_synthetic_data(rows=500, seed=22)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    scenarios = generate_scenarios(
        data,
        "Sales",
        "TV",
        graph=graph,
        model_kind="fitted",
        n_bootstrap=20,
        seed=11,
    )

    assert len(scenarios) == 3
    assert all(scenario.n_bootstrap == 20 for scenario in scenarios)
    assert all(len(scenario.effect_distribution) == 20 for scenario in scenarios)
    assert all(scenario.effect_ci_lower is not None for scenario in scenarios)


def test_scenario_generation_excludes_identifiers_unless_overridden():
    data = generate_synthetic_data(rows=500, seed=31)
    data["student_id"] = range(len(data))
    numeric = list(data.select_dtypes(include="number").columns)
    graph = build_assumption_graph(numeric, "Sales")

    with pytest.raises(ValueError, match="Identifier columns are excluded"):
        generate_scenarios(
            data,
            "Sales",
            "student_id",
            graph=graph,
            model_kind="fitted",
        )

    scenarios = generate_scenarios(
        data,
        "Sales",
        "student_id",
        graph=graph,
        model_kind="fitted",
        include_identifiers=True,
    )
    assert "student_id" in scenarios[0].interventions


def test_outcome_cannot_be_a_scenario_intervention():
    data = generate_synthetic_data(rows=500, seed=32)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    with pytest.raises(ValueError, match="outcome variable cannot also be"):
        generate_scenarios(
            data,
            "Sales",
            ["TV", "Sales"],
            graph=graph,
            )


def test_llm_json_parser_and_validation():
    parsed = parse_json_object('```json\n{"interventions":{"TV":120}}\n```')
    interventions = validate_interventions(parsed, ["TV", "Radio", "Sales"])
    assert interventions == {"TV": 120.0}


def test_llm_rejects_unknown_variable():
    parsed = {"interventions": {"Unknown": 10}}
    try:
        validate_interventions(parsed, ["TV", "Radio"])
    except ValueError:
        assert True
    else:
        assert False
