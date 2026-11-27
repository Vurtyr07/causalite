from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from src.causal.graph_builder import build_assumption_graph
from src.causal.simulation_engine import SimulationResult, StructuralSimulationEngine
from src.data.preprocessing import (
    detect_identifier_columns,
    eligible_numeric_columns,
)
from src.utils.constants import (
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_MONTE_CARLO_SAMPLES,
    DEFAULT_RANDOM_SEED,
    SCENARIO_INTERVENTION_PERCENTAGES,
)


@dataclass
class Scenario:
    name: str
    interventions: dict[str, float]
    baseline_mean: float
    intervention_mean: float
    absolute_change: float
    percentage_change: float
    lower_interval: float
    upper_interval: float
    assumptions: str
    outcome: str = "Sales"
    values: dict[str, object] | None = None
    baseline_lower_interval: float | None = None
    baseline_upper_interval: float | None = None
    intervention_lower_interval: float | None = None
    intervention_upper_interval: float | None = None
    model_description: str = ""
    intervention_magnitude: float = 0.0
    effect_ci_lower: float | None = None
    effect_ci_upper: float | None = None
    effect_std_error: float | None = None
    n_bootstrap: int | None = None
    effect_distribution: tuple[float, ...] | None = None
    confidence_level: int = DEFAULT_CONFIDENCE_LEVEL


def _scenario_from_result(
    name: str,
    interventions: dict[str, float],
    outcome: str,
    result: SimulationResult,
    values: dict[str, float],
    baseline_values: dict[str, float],
    assumptions: str,
) -> Scenario:
    return Scenario(
        name=name,
        interventions=interventions,
        baseline_mean=result.baseline_mean,
        intervention_mean=result.intervention_mean,
        absolute_change=result.absolute_change,
        percentage_change=result.percentage_change,
        lower_interval=result.lower_interval,
        upper_interval=result.upper_interval,
        assumptions=assumptions,
        outcome=outcome,
        values=values,
        baseline_lower_interval=result.baseline_lower_interval,
        baseline_upper_interval=result.baseline_upper_interval,
        intervention_lower_interval=result.intervention_lower_interval,
        intervention_upper_interval=result.intervention_upper_interval,
        model_description=result.model_description,
        intervention_magnitude=sum(
            abs(float(values[variable]) - float(baseline_values[variable]))
            for variable in interventions
        ),
        effect_ci_lower=result.effect_ci_lower,
        effect_ci_upper=result.effect_ci_upper,
        effect_std_error=result.effect_std_error,
        n_bootstrap=result.n_bootstrap,
        effect_distribution=result.effect_distribution,
        confidence_level=result.confidence_level,
    )


def _simulation_configuration(
    data: pd.DataFrame,
    outcome: str,
    graph: nx.DiGraph | None,
    model_kind: str,
    include_identifiers: bool,
) -> tuple[nx.DiGraph, str, dict[str, float]]:
    numeric = eligible_numeric_columns(data, include_identifiers)
    if outcome not in numeric:
        identifier_reason = detect_identifier_columns(data).get(outcome)
        if identifier_reason and not include_identifiers:
            raise ValueError(
                f"{outcome} is excluded as a likely identifier: "
                f"{identifier_reason} Enable the explicit identifier override "
                "to include it."
            )
        raise ValueError(f"{outcome} must be a numeric outcome variable.")
    if model_kind not in {"auto", "fitted"}:
        raise ValueError(f"Unknown simulation model kind: {model_kind}")
    model_kind = "fitted"
    if graph is None:
        graph = build_assumption_graph(numeric, outcome)
    elif not include_identifiers:
        identifiers = detect_identifier_columns(data)
        excluded = set(graph.nodes).intersection(identifiers)
        if excluded:
            details = "; ".join(
                f"{variable}: {identifiers[variable]}"
                for variable in sorted(excluded)
            )
            raise ValueError(
                "Identifier columns are excluded from simulation by default: "
                f"{details} Enable the explicit identifier override to include them."
            )
    baseline_values = data[numeric].mean().to_dict()
    return graph, model_kind, {key: float(value) for key, value in baseline_values.items()}


def simulate_scenario(
    data: pd.DataFrame,
    outcome: str,
    interventions: dict[str, float] | None = None,
    name: str = "Baseline",
    graph: nx.DiGraph | None = None,
    model_kind: str = "auto",
    n_samples: int = DEFAULT_MONTE_CARLO_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
    include_identifiers: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_COUNT,
    confidence_level: int = DEFAULT_CONFIDENCE_LEVEL,
    transformations: dict[str, str] | None = None,
) -> Scenario:
    graph, model_kind, baseline_values = _simulation_configuration(
        data, outcome, graph, model_kind, include_identifiers
    )
    interventions = interventions or {}
    if outcome in interventions:
        raise ValueError("The outcome variable cannot also be an intervention.")
    unsupported = set(interventions) - set(baseline_values)
    if unsupported:
        identifiers = detect_identifier_columns(data)
        excluded_identifiers = unsupported.intersection(identifiers)
        if excluded_identifiers and not include_identifiers:
            details = "; ".join(
                f"{variable}: {identifiers[variable]}"
                for variable in sorted(excluded_identifiers)
            )
            raise ValueError(
                "Identifier columns are excluded from scenario generation by "
                f"default: {details} Enable the explicit identifier override to include them."
            )
        raise ValueError(
            f"Intervention variables must be eligible numeric columns: {sorted(unsupported)}"
        )
    engine = StructuralSimulationEngine(seed=seed)
    result = engine.simulate(
        data,
        graph,
        outcome,
        interventions,
        n_samples=n_samples,
        model_kind=model_kind,
        seed=seed,
        include_identifiers=include_identifiers,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        transformations=transformations,
    )
    values = {**baseline_values, **interventions}
    assumptions = (
        "Baseline values are dataset means. A linear structural model is "
        "fitted under the declared DAG; this is assumption-based."
    )
    transformed_variables = [
        variable
        for variable, transform in (transformations or {}).items()
        if transform == "log1p"
    ]
    if transformed_variables:
        assumptions += (
            " The fitted structural equations apply log1p to predictor(s): "
            + ", ".join(sorted(transformed_variables))
            + "."
        )
    if interventions:
        assumptions += " Interventions: " + ", ".join(
            f"{variable}={value:g}" for variable, value in interventions.items()
        ) + "."
        extrapolated = [
            variable
            for variable, value in interventions.items()
            if value < data[variable].min() or value > data[variable].max()
        ]
        if extrapolated:
            assumptions += (
                " Extrapolation beyond observed data ranges for: "
                + ", ".join(extrapolated)
                + "."
            )
    else:
        assumptions += " No intervention; this is the baseline scenario."
    return _scenario_from_result(
        name,
        interventions,
        outcome,
        result,
        values,
        baseline_values,
        assumptions,
    )


def generate_scenarios(
    data: pd.DataFrame,
    outcome: str,
    intervention_variable: str | list[str],
    levels: dict[str, float] | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    graph: nx.DiGraph | None = None,
    model_kind: str = "auto",
    n_samples: int = DEFAULT_MONTE_CARLO_SAMPLES,
    include_identifiers: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_COUNT,
    confidence_level: int = DEFAULT_CONFIDENCE_LEVEL,
    transformations: dict[str, str] | None = None,
) -> list[Scenario]:
    if outcome not in data.columns:
        raise ValueError(f"Unknown outcome variable: {outcome}")
    intervention_variables = (
        [intervention_variable]
        if isinstance(intervention_variable, str)
        else list(intervention_variable)
    )
    if not intervention_variables:
        raise ValueError("Select at least one intervention variable.")
    if outcome in intervention_variables:
        raise ValueError("The outcome variable cannot also be an intervention.")
    graph, model_kind, baseline_values = _simulation_configuration(
        data, outcome, graph, model_kind, include_identifiers
    )
    unknown = set(intervention_variables) - set(baseline_values)
    if unknown:
        identifiers = detect_identifier_columns(data)
        excluded_identifiers = unknown.intersection(identifiers)
        if excluded_identifiers and not include_identifiers:
            details = "; ".join(
                f"{variable}: {identifiers[variable]}"
                for variable in sorted(excluded_identifiers)
            )
            raise ValueError(
                "Identifier columns are excluded from scenario generation by "
                f"default: {details} Enable the explicit identifier override to include them."
            )
        raise ValueError(
            f"Intervention variables must be eligible numeric columns: {sorted(unknown)}"
        )
    levels = levels or {
        name: percentage / 100
        for name, percentage in SCENARIO_INTERVENTION_PERCENTAGES.items()
    }
    scenarios = []

    for name, fraction in levels.items():
        interventions = {}
        for variable in intervention_variables:
            baseline = baseline_values[variable]
            standard_deviation = float(data[variable].std())
            if not np.isfinite(standard_deviation):
                standard_deviation = 0.0
            scale = max(abs(baseline), standard_deviation)
            if scale <= 1e-12:
                scale = 1.0
            interventions[variable] = baseline + float(fraction) * scale
        scenarios.append(
            simulate_scenario(
                data,
                outcome,
                interventions,
                name=name,
                graph=graph,
                model_kind=model_kind,
                n_samples=n_samples,
                seed=seed,
                include_identifiers=include_identifiers,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                transformations=transformations,
            )
        )
    return scenarios
