from dataclasses import dataclass

import pandas as pd

from src.scenarios.scenario_generator import Scenario
from src.scenarios.extrapolation import filter_scenarios_for_recommendation


@dataclass
class DecisionResult:
    recommended: str
    rationale: str
    priority: str


def recommend_scenario(
    scenarios: list[Scenario],
    priority: str = "Maximize outcome",
    data: pd.DataFrame | None = None,
    include_extrapolated: bool = False,
) -> DecisionResult:
    if not scenarios:
        return DecisionResult("None", "No scenarios are available.", priority)

    eligible_scenarios = filter_scenarios_for_recommendation(
        scenarios,
        data,
        include_extrapolated,
    )
    excluded_count = len(scenarios) - len(eligible_scenarios)
    if not eligible_scenarios:
        return DecisionResult(
            "None",
            (
                "No eligible scenarios remain; all scenarios are extrapolated "
                "or their intervention ranges could not be assessed."
            ),
            priority,
        )
    scenarios = eligible_scenarios

    if priority in {
        "Minimize cost",
        "Minimize expenditure",
        "Minimize intervention magnitude",
    }:
        chosen = min(
            scenarios,
            key=lambda item: item.intervention_magnitude,
        )
        rationale = (
            "Selected the scenario with the smallest intervention magnitude as a "
            "cost proxy; no monetary cost is calculated."
        )
    elif priority in {
        "Balance outcome and cost",
        "Balance revenue and expenditure",
        "Balance outcome gain and intervention magnitude",
    }:
        chosen = max(
            scenarios,
            key=lambda item: max(item.absolute_change, 0.0)
            / max(item.intervention_magnitude, 1e-12),
        )
        rationale = (
            "Selected the scenario with the highest non-negative outcome gain "
            "per unit of intervention magnitude, used as a cost proxy."
        )
    else:
        chosen = max(scenarios, key=lambda item: item.intervention_mean)
        rationale = (
            "Selected the scenario with the highest calculated mean intervention outcome."
        )
    if excluded_count:
        rationale += (
            f" Excluded {excluded_count} extrapolated or unassessed scenario(s) "
            "from recommendations."
        )

    return DecisionResult(chosen.name, rationale, priority)
