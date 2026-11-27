from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from src.causal.graph_builder import build_dag
from tests.synthetic import DEFAULT_SYNTHETIC_DAG
from tests.synthetic import TRUE_COEFFICIENTS, generate_synthetic_data
from src.scenarios.scenario_generator import Scenario
from src.scenarios.sensitivity import (
    graph_robustness,
    one_at_a_time_sensitivity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_one_at_a_time_sensitivity_is_reproducible_and_matches_synthetic_effect():
    data = generate_synthetic_data(rows=800, seed=42)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    tv_baseline = float(data["TV"].mean())
    arguments = {
        "data": data,
        "graph": graph,
        "outcome": "Sales",
        "interventions": {"TV": tv_baseline},
        "pct": 10,
        "seed": 19,
    }

    first = one_at_a_time_sensitivity(**arguments)
    second = one_at_a_time_sensitivity(**arguments)

    pd.testing.assert_frame_equal(first, second)
    expected_delta = max(abs(tv_baseline), float(data["TV"].std())) * 0.1
    expected_effect = TRUE_COEFFICIENTS["sales_from_tv"] * expected_delta
    assert first.iloc[0]["Variable"] == "TV"
    assert first.iloc[0]["Plus impact vs original scenario"] == pytest.approx(
        expected_effect,
        rel=0.5,
    )
    assert first.iloc[0]["Minus impact vs original scenario"] == pytest.approx(
        -expected_effect,
        rel=0.5,
    )


def test_graph_robustness_is_reproducible_and_preserves_required_paths():
    data = generate_synthetic_data(rows=400, seed=42)
    graph = build_dag(list(data.columns), DEFAULT_SYNTHETIC_DAG)
    interventions = {"TV": float(data["TV"].mean()) + 10.0}

    first = graph_robustness(data, graph, "Sales", interventions, seed=7)
    second = graph_robustness(data, graph, "Sales", interventions, seed=7)

    expected_effect = TRUE_COEFFICIENTS["sales_from_tv"] * 10.0
    assert first.original_effect == pytest.approx(expected_effect, rel=0.5)
    pd.testing.assert_frame_equal(first.modifications, second.modifications)
    pd.testing.assert_frame_equal(first.rejected_changes, second.rejected_changes)
    assert first.effect_minimum <= first.original_effect <= first.effect_maximum
    assert first.effect_range == pytest.approx(
        first.effect_maximum - first.effect_minimum
    )
    assert (first.modifications["Graph modification"] == "Remove edge").any()
    assert (first.modifications["Graph modification"] == "Add plausible edge").any()
    assert first.rejected_changes["Reason"].str.contains(
        "acyclic",
        case=False,
    ).any()
    assert first.rejected_changes["Reason"].str.contains(
        "directed path",
        case=False,
    ).any()

    for _, row in first.modifications.iloc[1:].iterrows():
        candidate = graph.copy()
        source, target = row["Changed edge"].split(" -> ")
        if row["Graph modification"] == "Remove edge":
            candidate.remove_edge(source, target)
        else:
            candidate.add_edge(source, target)
        assert nx.is_directed_acyclic_graph(candidate)
        assert nx.has_path(candidate, "TV", "Sales")

