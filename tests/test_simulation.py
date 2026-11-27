import numpy as np
import pandas as pd
import pytest

from src.causal.simulation_engine import StructuralSimulationEngine
from src.causal.graph_builder import build_dag
from tests.synthetic import DEFAULT_SYNTHETIC_DAG
from tests.synthetic import generate_synthetic_data




def test_fitted_dag_simulation_uses_declared_relationships():
    rng = np.random.default_rng(42)
    treatment = rng.normal(10, 2, 500)
    second = rng.normal(5, 1, 500)
    outcome = 3 + 2 * treatment - 0.5 * second + rng.normal(0, 0.2, 500)
    data = pd.DataFrame({"Treatment": treatment, "Second": second, "Outcome": outcome})
    graph = build_dag(
        ["Treatment", "Second", "Outcome"],
        [("Treatment", "Outcome"), ("Second", "Outcome")],
    )
    result = StructuralSimulationEngine().simulate(
        data,
        graph,
        "Outcome",
        {"Treatment": float(treatment.mean()) + 3, "Second": float(second.mean()) + 2},
        model_kind="fitted",
        seed=17,
    )
    assert result.absolute_change == pytest.approx(2 * 3 - 0.5 * 2, abs=0.1)
    assert "fitted from the dataset" in result.model_description


def test_fitted_bootstrap_is_reproducible_for_a_fixed_seed():
    data = generate_synthetic_data(rows=500, seed=42)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    arguments = {
        "data": data,
        "graph": graph,
        "outcome": "Sales",
        "interventions": {"TV": float(data["TV"].mean()) + 10},
        "model_kind": "fitted",
        "seed": 17,
        "n_bootstrap": 200,
    }

    first = StructuralSimulationEngine().simulate(**arguments)
    second = StructuralSimulationEngine().simulate(**arguments)

    assert first.effect_distribution == second.effect_distribution
    assert first.effect_ci_lower == second.effect_ci_lower
    assert first.effect_ci_upper == second.effect_ci_upper
    assert first.effect_std_error == second.effect_std_error
    assert first.n_bootstrap == 200
    assert len(first.effect_distribution) == 200


def test_fitted_bootstrap_interval_covers_true_effect_across_seeds():
    graph = build_dag(
        ["Seasonality", "TV", "Radio", "Price", "Sales"],
        DEFAULT_SYNTHETIC_DAG,
    )
    covered = 0
    true_effect = 0.04 * 10

    for seed in range(100):
        data = generate_synthetic_data(rows=2000, seed=seed)
        result = StructuralSimulationEngine().simulate(
            data,
            graph,
            "Sales",
            {"TV": float(data["TV"].mean()) + 10},
            model_kind="fitted",
            seed=seed,
            n_bootstrap=200,
        )
        covered += result.effect_ci_lower <= true_effect <= result.effect_ci_upper

    assert covered >= 90


def test_fitted_bootstrap_interval_widens_with_less_training_data():
    data = generate_synthetic_data(rows=2000, seed=42)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    widths = []

    for sample in (data.iloc[:100], data):
        result = StructuralSimulationEngine().simulate(
            sample,
            graph,
            "Sales",
            {"TV": float(sample["TV"].mean()) + 10},
            model_kind="fitted",
            seed=42,
            n_bootstrap=200,
        )
        widths.append(result.effect_ci_upper - result.effect_ci_lower)

    assert widths[0] > widths[1]


def test_fitted_simulation_requires_multiple_bootstrap_iterations():
    data = generate_synthetic_data(rows=100, seed=42)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)

    with pytest.raises(ValueError, match="at least 2"):
        StructuralSimulationEngine().simulate(
            data,
            graph,
            "Sales",
            model_kind="fitted",
            n_bootstrap=1,
        )


def test_intervention_without_path_to_outcome_is_rejected():
    rng = np.random.default_rng(18)
    data = pd.DataFrame(
        {
            "A": rng.normal(size=40),
            "B": rng.normal(size=40),
            "Y": rng.normal(size=40),
        }
    )
    graph = build_dag(["A", "B", "Y"], [("A", "Y")])
    with pytest.raises(ValueError, match="no directed path"):
        StructuralSimulationEngine().simulate(
            data, graph, "Y", {"B": 4}, model_kind="fitted"
        )


def test_identifier_node_is_excluded_unless_explicitly_overridden():
    rng = np.random.default_rng(18)
    identifiers = np.arange(1, 101)
    treatment = rng.normal(size=100)
    outcome = 2 * treatment + rng.normal(0, 0.1, size=100)
    data = pd.DataFrame(
        {"student_id": identifiers, "Treatment": treatment, "Outcome": outcome}
    )
    graph = build_dag(
        ["student_id", "Treatment", "Outcome"],
        [("student_id", "Outcome"), ("Treatment", "Outcome")],
    )
    engine = StructuralSimulationEngine()
    with pytest.raises(ValueError, match="Identifier columns are excluded"):
        engine.simulate(
            data,
            graph,
            "Outcome",
            {"student_id": 60},
            model_kind="fitted",
        )

    result = engine.simulate(
        data,
        graph,
        "Outcome",
        {"student_id": 60},
        model_kind="fitted",
        include_identifiers=True,
    )
    assert np.isfinite(result.intervention_mean)
