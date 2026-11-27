from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils.constants import EXTRAPOLATION_PERCENTILES


STATUS_INSIDE_RANGE = "Inside observed range"
STATUS_CAUTION = "Caution: outside 5th-95th percentile band"
STATUS_EXTRAPOLATION = "Extrapolation: outside observed range"
STATUS_COLUMN = "Extrapolation status"
_ASSUMPTION_MARKER = "Intervention range assessment:"

EXTRAPOLATION_REPORT_COLUMNS = [
    "Variable",
    "Observed minimum",
    "Observed maximum",
    "5th percentile",
    "95th percentile",
    "Intervention value",
    STATUS_COLUMN,
]


def extrapolation_report(
    data: pd.DataFrame,
    interventions: dict[str, float],
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame.")
    if not isinstance(interventions, dict):
        raise ValueError("interventions must map variable names to numeric values.")

    rows = []
    for variable, value in interventions.items():
        if not isinstance(variable, str) or variable not in data.columns:
            raise ValueError(f"Unknown intervention variable: {variable}")
        if isinstance(value, bool):
            raise ValueError(f"Intervention for {variable} must be a finite number.")
        try:
            intervention_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Intervention for {variable} must be a finite number."
            ) from error
        if not np.isfinite(intervention_value):
            raise ValueError(f"Intervention for {variable} must be a finite number.")
        if not pd.api.types.is_numeric_dtype(data[variable]):
            raise ValueError(f"Intervention variable {variable} must be numeric.")

        observed = data[variable].to_numpy(dtype=float)
        observed = observed[np.isfinite(observed)]
        if not len(observed):
            raise ValueError(
                f"Intervention variable {variable} has no finite observed values."
            )
        observed_minimum = float(np.min(observed))
        observed_maximum = float(np.max(observed))
        percentile_5, percentile_95 = np.percentile(
            observed,
            EXTRAPOLATION_PERCENTILES,
        )
        if (
            intervention_value < observed_minimum
            or intervention_value > observed_maximum
        ):
            status = STATUS_EXTRAPOLATION
        elif intervention_value < percentile_5 or intervention_value > percentile_95:
            status = STATUS_CAUTION
        else:
            status = STATUS_INSIDE_RANGE
        rows.append(
            {
                "Variable": variable,
                "Observed minimum": observed_minimum,
                "Observed maximum": observed_maximum,
                "5th percentile": float(percentile_5),
                "95th percentile": float(percentile_95),
                "Intervention value": intervention_value,
                STATUS_COLUMN: status,
            }
        )
    return pd.DataFrame(rows, columns=EXTRAPOLATION_REPORT_COLUMNS)


def style_extrapolation_report(report: pd.DataFrame) -> Any:
    if report.empty or STATUS_COLUMN not in report.columns:
        return report.style
    colors = {
        STATUS_INSIDE_RANGE: "background-color: #d4edda; color: #155724",
        STATUS_CAUTION: "background-color: #fff3cd; color: #856404",
        STATUS_EXTRAPOLATION: "background-color: #f8d7da; color: #721c24",
    }
    return report.style.map(
        lambda value: colors.get(value, ""),
        subset=[STATUS_COLUMN],
    )


def annotate_scenario_extrapolation(
    scenario: Any,
    data: pd.DataFrame,
) -> pd.DataFrame:
    try:
        report = extrapolation_report(data, scenario.interventions)
    except ValueError as error:
        prior_assumptions = scenario.assumptions.split(
            _ASSUMPTION_MARKER,
            1,
        )[0].rstrip()
        scenario.assumptions = (
            f"{prior_assumptions} {_ASSUMPTION_MARKER} unavailable: {error}"
        ).strip()
        return pd.DataFrame(columns=EXTRAPOLATION_REPORT_COLUMNS)
    if report.empty:
        return report
    prior_assumptions = scenario.assumptions.split(_ASSUMPTION_MARKER, 1)[0].rstrip()
    assessments = "; ".join(
        f"{row['Variable']}={row['Intervention value']:g}: {row[STATUS_COLUMN]}"
        for _, row in report.iterrows()
    )
    scenario.assumptions = (
        f"{prior_assumptions} {_ASSUMPTION_MARKER} {assessments}."
    ).strip()
    return report


def is_scenario_extrapolated(
    scenario: Any,
    data: pd.DataFrame | None = None,
) -> bool:
    if data is not None:
        try:
            report = extrapolation_report(data, scenario.interventions)
        except ValueError:
            return True
        return bool((report[STATUS_COLUMN] == STATUS_EXTRAPOLATION).any())
    assumptions = getattr(scenario, "assumptions", "")
    return (
        STATUS_EXTRAPOLATION in assumptions
        or "Extrapolation beyond observed data ranges" in assumptions
    )


def filter_scenarios_for_recommendation(
    scenarios: Sequence[Any],
    data: pd.DataFrame | None = None,
    include_extrapolated: bool = False,
) -> list[Any]:
    if include_extrapolated:
        return list(scenarios)
    return [
        scenario
        for scenario in scenarios
        if not is_scenario_extrapolated(scenario, data)
    ]


def scenarios_extrapolation_report(
    data: pd.DataFrame,
    scenarios: Sequence[Any],
) -> pd.DataFrame:
    reports = []
    for scenario in scenarios:
        report = extrapolation_report(data, scenario.interventions)
        if report.empty:
            continue
        report.insert(0, "Scenario", scenario.name)
        reports.append(report)
    if not reports:
        return pd.DataFrame(
            columns=["Scenario", *EXTRAPOLATION_REPORT_COLUMNS]
        )
    return pd.concat(reports, ignore_index=True)
