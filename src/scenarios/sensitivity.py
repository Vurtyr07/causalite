from dataclasses import dataclass
from typing import Mapping

import networkx as nx
import numpy as np
import pandas as pd

from src.causal.graph_builder import validate_dag
from src.scenarios.scenario_generator import simulate_scenario
from src.utils.constants import (
    DEFAULT_RANDOM_SEED,
    MIN_BOOTSTRAP_COUNT,
    MIN_MONTE_CARLO_SAMPLES,
)


@dataclass
class GraphRobustnessResult:
    original_effect: float
    modifications: pd.DataFrame
    rejected_changes: pd.DataFrame
    effect_minimum: float
    effect_maximum: float
    effect_range: float


def _validate_sensitivity_inputs(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    outcome: str,
    interventions: Mapping[str, float],
) -> dict[str, float]:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame.")
    if not isinstance(graph, nx.DiGraph):
        raise ValueError("graph must be a directed NetworkX graph.")
    valid, message = validate_dag(graph)
    if not valid:
        raise ValueError(message)
    if outcome not in data.columns or outcome not in graph:
        raise ValueError(f"Unknown outcome variable: {outcome}")
    if not isinstance(interventions, Mapping) or not interventions:
        raise ValueError("Provide at least one intervention variable and value.")
    if any(not isinstance(variable, str) for variable in interventions):
        raise ValueError("Intervention variable names must be strings.")
    validated = {}
    for variable, value in interventions.items():
        if variable == outcome:
            raise ValueError("The outcome variable cannot also be an intervention.")
        if variable not in graph or variable not in data.columns:
            raise ValueError(f"Unknown intervention variable: {variable}")
        if not nx.has_path(graph, variable, outcome):
            raise ValueError(
                f"{variable} has no directed path to {outcome} in the causal graph."
            )
        if isinstance(value, bool):
            raise ValueError(f"Intervention for {variable} must be a finite number.")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Intervention for {variable} must be a finite number."
            ) from error
        if not np.isfinite(numeric_value):
            raise ValueError(f"Intervention for {variable} must be a finite number.")
        validated[variable] = numeric_value
    return validated


def _scenario_effect(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    outcome: str,
    interventions: dict[str, float],
    seed: int,
    model_kind: str,
) -> float:
    scenario = simulate_scenario(
        data,
        outcome,
        interventions,
        graph=graph,
        model_kind=model_kind,
        n_samples=MIN_MONTE_CARLO_SAMPLES,
        seed=seed,
        n_bootstrap=MIN_BOOTSTRAP_COUNT,
    )
    return float(scenario.absolute_change)


def one_at_a_time_sensitivity(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    outcome: str,
    interventions: Mapping[str, float],
    pct: float = 10,
    seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Measure separate positive and negative changes around a scenario."""
    validated = _validate_sensitivity_inputs(data, graph, outcome, interventions)
    if isinstance(pct, bool):
        raise ValueError("pct must be a finite positive percentage.")
    try:
        percentage = float(pct)
    except (TypeError, ValueError) as error:
        raise ValueError("pct must be a finite positive percentage.") from error
    if not np.isfinite(percentage) or percentage <= 0:
        raise ValueError("pct must be a finite positive percentage.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    original_effect = _scenario_effect(
        data,
        graph,
        outcome,
        validated,
        int(seed),
        "auto",
    )
    records = []
    for variable in sorted(validated):
        current_value = validated[variable]
        standard_deviation = float(data[variable].std())
        if not np.isfinite(standard_deviation):
            standard_deviation = 0.0
        scale = max(abs(current_value), standard_deviation)
        if scale <= 1e-12:
            scale = 1.0
        change = scale * percentage / 100.0
        plus_value = current_value + change
        minus_value = current_value - change

        plus_interventions = {**validated, variable: plus_value}
        minus_interventions = {**validated, variable: minus_value}
        plus_scenario = _scenario_effect(
            data,
            graph,
            outcome,
            plus_interventions,
            int(seed),
            "auto",
        )
        minus_scenario = _scenario_effect(
            data,
            graph,
            outcome,
            minus_interventions,
            int(seed),
            "auto",
        )
        plus_impact = plus_scenario - original_effect
        minus_impact = minus_scenario - original_effect
        records.append(
            {
                "Variable": variable,
                "Original input": current_value,
                "Change amount": change,
                "Plus input": plus_value,
                "Minus input": minus_value,
                "Original scenario effect": original_effect,
                "Plus effect vs baseline": plus_scenario,
                "Minus effect vs baseline": minus_scenario,
                "Plus impact vs original scenario": plus_impact,
                "Minus impact vs original scenario": minus_impact,
                "Absolute impact": max(abs(plus_impact), abs(minus_impact)),
            }
        )
    result = pd.DataFrame(records)
    return result.sort_values(
        "Absolute impact",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)


def graph_robustness(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    outcome: str,
    interventions: Mapping[str, float],
    seed: int = DEFAULT_RANDOM_SEED,
) -> GraphRobustnessResult:
    """Estimate intervention-effect sensitivity to nearby DAG edge changes."""
    validated = _validate_sensitivity_inputs(data, graph, outcome, interventions)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    original_effect = _scenario_effect(
        data,
        graph,
        outcome,
        validated,
        int(seed),
        "auto",
    )
    modification_rows = [
        {
            "Graph modification": "Original graph",
            "Changed edge": "None",
            "Estimated effect": original_effect,
            "Difference from original effect": 0.0,
        }
    ]
    rejected_rows = []
    required_interventions = tuple(validated)

    def preserves_paths(candidate: nx.DiGraph) -> bool:
        return all(
            variable in candidate
            and outcome in candidate
            and nx.has_path(candidate, variable, outcome)
            for variable in required_interventions
        )

    def evaluate_change(
        label: str,
        changed_edge: tuple[str, str],
        candidate: nx.DiGraph,
    ) -> None:
        valid, message = validate_dag(candidate)
        edge_name = f"{changed_edge[0]} -> {changed_edge[1]}"
        if not valid:
            rejected_rows.append(
                {
                    "Graph modification": label,
                    "Changed edge": edge_name,
                    "Reason": message,
                }
            )
            return
        if not preserves_paths(candidate):
            rejected_rows.append(
                {
                    "Graph modification": label,
                    "Changed edge": edge_name,
                    "Reason": (
                        "Rejected because at least one intervention would lose "
                        "its directed path to the outcome."
                    ),
                }
            )
            return
        effect = _scenario_effect(
            data,
            candidate,
            outcome,
            validated,
            int(seed),
            "fitted",
        )
        modification_rows.append(
            {
                "Graph modification": label,
                "Changed edge": edge_name,
                "Estimated effect": effect,
                "Difference from original effect": effect - original_effect,
            }
        )

    for source, target in sorted(graph.edges):
        candidate = graph.copy()
        candidate.remove_edge(source, target)
        evaluate_change("Remove edge", (source, target), candidate)

    relevant_nodes = nx.ancestors(graph, outcome) | {outcome}
    candidate_edges = {
        (source, outcome)
        for source in relevant_nodes
        if source != outcome and not graph.has_edge(source, outcome)
    }
    for intervention in required_interventions:
        for node in relevant_nodes:
            if node != intervention:
                candidate_edges.add((intervention, node))
                candidate_edges.add((node, intervention))

    for source, target in sorted(candidate_edges):
        if source == target or graph.has_edge(source, target):
            continue
        candidate = graph.copy()
        candidate.add_edge(source, target)
        evaluate_change("Add plausible edge", (source, target), candidate)

    modifications = pd.DataFrame(
        modification_rows,
        columns=[
            "Graph modification",
            "Changed edge",
            "Estimated effect",
            "Difference from original effect",
        ],
    )
    effects = modifications["Estimated effect"].to_numpy(dtype=float)
    effect_minimum = float(np.min(effects))
    effect_maximum = float(np.max(effects))
    return GraphRobustnessResult(
        original_effect=original_effect,
        modifications=modifications,
        rejected_changes=pd.DataFrame(
            rejected_rows,
            columns=["Graph modification", "Changed edge", "Reason"],
        ),
        effect_minimum=effect_minimum,
        effect_maximum=effect_maximum,
        effect_range=effect_maximum - effect_minimum,
    )
