from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.causal.simulation_engine import StructuralSimulationEngine
from src.causal.transforms import (
    LINEAR_TRANSFORM,
    LOG1P_TRANSFORM,
    compare_transforms,
)


def _outcome_graph():
    return nx.DiGraph([("Spend", "Sales"), ("Control", "Sales")])


def test_linear_synthetic_relationship_recommends_linear():
    rng = np.random.default_rng(42)
    spend = rng.uniform(0, 100, 800)
    control = rng.normal(size=800)
    data = pd.DataFrame(
        {
            "Spend": spend,
            "Control": control,
            "Sales": 4 + 0.8 * spend + 2 * control + rng.normal(0, 0.3, 800),
        }
    )

    report = compare_transforms(data, _outcome_graph(), "Sales", "Spend")

    assert report.recommendation == LINEAR_TRANSFORM
    assert report.linear_rmse_mean < report.log1p_rmse_mean
    assert len(report.response_curve) == 100


def test_logarithmic_synthetic_relationship_recommends_log1p():
    rng = np.random.default_rng(42)
    spend = rng.uniform(0, 100, 800)
    control = rng.normal(size=800)
    data = pd.DataFrame(
        {
            "Spend": spend,
            "Control": control,
            "Sales": (
                4
                + 12 * np.log1p(spend)
                + 2 * control
                + rng.normal(0, 0.3, 800)
            ),
        }
    )

    report = compare_transforms(data, _outcome_graph(), "Sales", "Spend")

    assert report.recommendation == LOG1P_TRANSFORM
    assert report.log1p_rmse_mean < report.linear_rmse_mean
    assert report.mean_rmse_improvement > report.improvement_threshold


def test_log1p_is_applied_during_fitting_and_intervention_prediction():
    spend = np.linspace(0, 100, 200)
    data = pd.DataFrame(
        {
            "Spend": spend,
            "Sales": 8 + 2.5 * np.log1p(spend),
        }
    )
    graph = nx.DiGraph([("Spend", "Sales")])
    intervention = 80.0

    result = StructuralSimulationEngine().simulate(
        data,
        graph,
        "Sales",
        {"Spend": intervention},
        model_kind="fitted",
        seed=7,
        n_bootstrap=2,
        transformations={"Spend": LOG1P_TRANSFORM},
    )
    expected_change = 2.5 * (
        np.log1p(intervention) - np.log1p(spend).mean()
    )

    assert result.absolute_change == pytest.approx(expected_change, abs=1e-8)
    assert "log1p transformed predictor(s): Spend" in result.model_description



def test_log1p_rejects_values_outside_its_domain():
    data = pd.DataFrame(
        {"Spend": [-1.0, *np.linspace(0, 10, 99)], "Sales": np.arange(100)}
    )

    with pytest.raises(ValueError, match="greater than -1"):
        compare_transforms(
            data,
            nx.DiGraph([("Spend", "Sales")]),
            "Sales",
            "Spend",
        )

