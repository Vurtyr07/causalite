import pandas as pd

from src.scenarios.scenario_generator import Scenario


def compare_scenarios(scenarios: list[Scenario]) -> pd.DataFrame:
    if not scenarios:
        return pd.DataFrame()
    intervention_columns = sorted(
        {variable for item in scenarios for variable in (item.values or {})}
    )
    rows = []
    for item in scenarios:
        row = {
            "Scenario": item.name,
            "Estimate Type": (
                "Predictive estimate"
                if item.model_description.startswith("Predictive what-if")
                else "Causal simulation"
            ),
            "Outcome": item.outcome,
            "Baseline Outcome": item.baseline_mean,
            "Intervention Outcome": item.intervention_mean,
            f"Predicted {item.outcome}": item.intervention_mean,
            "Absolute Change": item.absolute_change,
            "Percentage Change": item.percentage_change,
            "Change %": item.percentage_change,
            "Intervention Magnitude": item.intervention_magnitude,
            "Lower Interval": item.lower_interval,
            "Upper Interval": item.upper_interval,
            f"{item.outcome} Lower {item.confidence_level}%": (
                item.intervention_lower_interval
            ),
            f"{item.outcome} Upper {item.confidence_level}%": (
                item.intervention_upper_interval
            ),
        }
        row.update(
            {
                variable: (item.values or {}).get(variable)
                for variable in intervention_columns
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
