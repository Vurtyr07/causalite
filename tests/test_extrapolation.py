import numpy as np
import pandas as pd

from src.decision.decision_engine import recommend_scenario
from src.scenarios.extrapolation import (
    STATUS_CAUTION,
    STATUS_COLUMN,
    STATUS_EXTRAPOLATION,
    STATUS_INSIDE_RANGE,
    annotate_scenario_extrapolation,
    extrapolation_report,
)
from src.scenarios.scenario_generator import Scenario


def _scenario(
    name: str,
    intervention: float,
    outcome: float,
    assumptions: str = "",
) -> Scenario:
    return Scenario(
        name=name,
        interventions={"feature": intervention},
        baseline_mean=0.0,
        intervention_mean=outcome,
        absolute_change=outcome,
        percentage_change=0.0,
        lower_interval=outcome - 1.0,
        upper_interval=outcome + 1.0,
        assumptions=assumptions,
        outcome="target",
    )


def test_minimum_and_maximum_values_are_within_observed_range():
    data = pd.DataFrame({"feature": np.arange(100, dtype=float)})
    report = extrapolation_report(
        data,
        {"feature": float(data["feature"].min())},
    )
    maximum_report = extrapolation_report(
        data,
        {"feature": float(data["feature"].max())},
    )

    assert report.iloc[0]["Observed minimum"] == 0.0
    assert maximum_report.iloc[0]["Observed maximum"] == 99.0
    assert report.iloc[0][STATUS_COLUMN] != STATUS_EXTRAPOLATION
    assert maximum_report.iloc[0][STATUS_COLUMN] != STATUS_EXTRAPOLATION


def test_percentile_caution_and_out_of_range_statuses():
    data = pd.DataFrame({"feature": np.arange(100, dtype=float)})
    caution = extrapolation_report(data, {"feature": 1.0})
    extrapolated = extrapolation_report(data, {"feature": -1.0})
    ordinary = extrapolation_report(data, {"feature": 50.0})

    assert caution.iloc[0][STATUS_COLUMN] == STATUS_CAUTION
    assert extrapolated.iloc[0][STATUS_COLUMN] == STATUS_EXTRAPOLATION
    assert ordinary.iloc[0][STATUS_COLUMN] == STATUS_INSIDE_RANGE


def test_extrapolated_scenarios_are_excluded_from_recommendations_by_default():
    data = pd.DataFrame({"feature": np.arange(100, dtype=float)})
    safe = _scenario("Observed range", 50.0, 5.0)
    extrapolated = _scenario("Extrapolated", 150.0, 50.0)

    decision = recommend_scenario(
        [safe, extrapolated],
        "Maximize outcome",
        data=data,
    )
    enabled_decision = recommend_scenario(
        [safe, extrapolated],
        "Maximize outcome",
        data=data,
        include_extrapolated=True,
    )

    assert decision.recommended == "Observed range"
    assert "Excluded 1" in decision.rationale
    assert enabled_decision.recommended == "Extrapolated"


def test_scenario_assumptions_include_extrapolation_status():
    data = pd.DataFrame({"feature": np.arange(100, dtype=float)})
    scenario = _scenario("Outside", 101.0, 2.0)

    report = annotate_scenario_extrapolation(scenario, data)

    assert report.iloc[0][STATUS_COLUMN] == STATUS_EXTRAPOLATION
    assert STATUS_EXTRAPOLATION in scenario.assumptions
