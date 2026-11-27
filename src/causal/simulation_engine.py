from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from src.causal.graph_builder import validate_dag
from src.causal.transforms import (
    fit_linear_equation,
    normalize_transformations,
    transform_feature_matrix,
)
from src.data.preprocessing import detect_identifier_columns
from src.utils.constants import (
    CONFIDENCE_INTERVAL_PERCENTILES,
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_MONTE_CARLO_SAMPLES,
    DEFAULT_RANDOM_SEED,
    MIN_BOOTSTRAP_COUNT,
    MIN_CAUSAL_ROWS,
    MIN_MONTE_CARLO_SAMPLES,
)


@dataclass
class SimulationResult:
    baseline_mean: float
    intervention_mean: float
    absolute_change: float
    percentage_change: float
    lower_interval: float
    upper_interval: float
    baseline_lower_interval: float | None = None
    baseline_upper_interval: float | None = None
    intervention_lower_interval: float | None = None
    intervention_upper_interval: float | None = None
    model_description: str = ""
    effect_ci_lower: float | None = None
    effect_ci_upper: float | None = None
    effect_std_error: float | None = None
    n_bootstrap: int | None = None
    effect_distribution: tuple[float, ...] | None = None
    confidence_level: int = DEFAULT_CONFIDENCE_LEVEL


class StructuralSimulationEngine:
    def __init__(self, seed: int = DEFAULT_RANDOM_SEED):
        self.rng = np.random.default_rng(seed)

    def simulate(
        self,
        data: pd.DataFrame,
        graph: nx.DiGraph,
        outcome: str,
        interventions: dict[str, float] | None = None,
        n_samples: int = DEFAULT_MONTE_CARLO_SAMPLES,
        model_kind: str = "fitted",
        seed: int | None = None,
        include_identifiers: bool = False,
        n_bootstrap: int = DEFAULT_BOOTSTRAP_COUNT,
        confidence_level: int = DEFAULT_CONFIDENCE_LEVEL,
        transformations: dict[str, str] | None = None,
    ) -> SimulationResult:
        if (
            isinstance(n_bootstrap, bool)
            or not isinstance(n_bootstrap, (int, np.integer))
            or n_bootstrap < MIN_BOOTSTRAP_COUNT
        ):
            raise ValueError(
                f"n_bootstrap must be an integer of at least {MIN_BOOTSTRAP_COUNT}."
            )
        if (
            isinstance(confidence_level, bool)
            or not isinstance(confidence_level, (int, np.integer))
            or int(confidence_level) not in CONFIDENCE_INTERVAL_PERCENTILES
        ):
            levels = ", ".join(
                f"{level}%" for level in CONFIDENCE_INTERVAL_PERCENTILES
            )
            raise ValueError(f"confidence_level must be one of: {levels}.")
        confidence_level = int(confidence_level)
        interventions = interventions or {}
        valid, message = validate_dag(graph)
        if not valid:
            raise ValueError(message)
        if not include_identifiers:
            identifiers = detect_identifier_columns(data)
            excluded = (
                set(graph.nodes)
                .union(interventions)
                .union({outcome})
                .intersection(identifiers)
            )
            if excluded:
                details = "; ".join(
                    f"{variable}: {identifiers[variable]}"
                    for variable in sorted(excluded)
                )
                raise ValueError(
                    "Identifier columns are excluded from simulation by default: "
                    f"{details} Enable the explicit identifier override to include them."
                )
        if outcome not in graph or outcome not in data.columns:
            raise ValueError(f"Unknown outcome variable: {outcome}")
        if outcome in interventions:
            raise ValueError("The outcome variable cannot also be intervened on.")
        if not set(graph.nodes).issubset(data.columns):
            raise ValueError("The causal graph contains variables missing from the dataset.")
        if not set(interventions).issubset(graph.nodes):
            raise ValueError("Every intervention variable must be in the causal graph.")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(value)
            for value in interventions.values()
        ):
            raise ValueError("Intervention values must be finite numbers.")
        transformations = normalize_transformations(
            transformations,
            graph.nodes,
        )
        for variable in interventions:
            if not nx.has_path(graph, variable, outcome):
                raise ValueError(
                    f"{variable} has no directed path to {outcome} in the causal graph."
                )

        numeric_columns = set(data.select_dtypes(include="number").columns)
        if not set(graph.nodes).issubset(numeric_columns):
            raise ValueError("All variables in the causal graph must be numeric.")

        if model_kind not in {"auto", "fitted"}:
            raise ValueError(f"Unknown simulation model kind: {model_kind}")
        return self._simulate_fitted_model(
            data,
            graph,
            outcome,
            interventions,
            n_samples,
            seed,
            n_bootstrap,
            confidence_level,
            transformations,
        )

    def _simulate_fitted_model(
        self,
        data: pd.DataFrame,
        graph: nx.DiGraph,
        outcome: str,
        interventions: dict[str, float],
        n_samples: int,
        seed: int | None,
        n_bootstrap: int,
        confidence_level: int,
        transformations: dict[str, str],
    ) -> SimulationResult:
        variables = list(graph.nodes)
        rows = data[variables].dropna()
        if len(rows) < MIN_CAUSAL_ROWS:
            raise ValueError(
                f"At least {MIN_CAUSAL_ROWS} complete numeric rows are required."
            )

        models: dict[
            str, tuple[list[str], float, np.ndarray, np.ndarray | None]
        ] = {}
        for variable in nx.topological_sort(graph):
            parents = list(graph.predecessors(variable))
            if not parents:
                continue
            intercept, coefficients, residuals = self._fit_linear_equation(
                transform_feature_matrix(
                    rows[parents].to_numpy(dtype=float),
                    parents,
                    transformations,
                ),
                rows[variable].to_numpy(dtype=float),
            )
            models[variable] = (parents, intercept, coefficients, residuals)

        rng = np.random.default_rng(seed) if seed is not None else self.rng

        def evaluate(
            changes: dict[str, float],
            positions: np.ndarray,
            equations: dict[
                str, tuple[list[str], float, np.ndarray, np.ndarray | None]
            ],
        ) -> np.ndarray:
            values: dict[str, np.ndarray] = {}
            for variable in nx.topological_sort(graph):
                if variable in changes:
                    values[variable] = np.full(
                        len(positions), changes[variable], dtype=float
                    )
                elif variable in equations:
                    parents, intercept, coefficients, residuals = equations[
                        variable
                    ]
                    features = np.column_stack(
                        [values[parent] for parent in parents]
                    )
                    features = transform_feature_matrix(
                        features,
                        parents,
                        transformations,
                    )
                    predictions = intercept + features @ coefficients
                    if residuals is not None:
                        predictions = predictions + residuals[positions]
                    values[variable] = predictions
                else:
                    values[variable] = rows[variable].to_numpy()[positions]
            return values[outcome]

        full_positions = np.arange(len(rows))
        draw_positions = rng.integers(
            0, len(rows), size=max(MIN_MONTE_CARLO_SAMPLES, int(n_samples))
        )
        baseline_points = evaluate({}, full_positions, models)
        intervention_points = evaluate(interventions, full_positions, models)
        baseline_draws = evaluate({}, draw_positions, models)
        intervention_draws = evaluate(interventions, draw_positions, models)

        bootstrap_effects = np.empty(n_bootstrap, dtype=float)
        topological_order = list(nx.topological_sort(graph))
        for iteration in range(n_bootstrap):
            bootstrap_rows = rows.iloc[
                rng.integers(0, len(rows), size=len(rows))
            ]
            bootstrap_models: dict[
                str, tuple[list[str], float, np.ndarray, np.ndarray | None]
            ] = {}
            for variable in topological_order:
                parents = list(graph.predecessors(variable))
                if not parents:
                    continue
                intercept, coefficients, _ = self._fit_linear_equation(
                    transform_feature_matrix(
                        bootstrap_rows[parents].to_numpy(dtype=float),
                        parents,
                        transformations,
                    ),
                    bootstrap_rows[variable].to_numpy(dtype=float),
                )
                bootstrap_models[variable] = (
                    parents,
                    intercept,
                    coefficients,
                    None,
                )
            bootstrap_baseline = evaluate(
                {},
                full_positions,
                bootstrap_models,
            )
            bootstrap_intervention = evaluate(
                interventions,
                full_positions,
                bootstrap_models,
            )
            bootstrap_effects[iteration] = float(
                np.mean(bootstrap_intervention - bootstrap_baseline)
            )

        model_description = (
            "Linear structural equations fitted from the dataset and declared "
            f"DAG; {n_bootstrap} bootstrap parameter refits"
        )
        if transformations:
            model_description += (
                "; log1p transformed predictor(s): "
                + ", ".join(sorted(transformations))
            )
        return self._result(
            baseline_draws,
            intervention_draws,
            model_description,
            baseline_point=float(np.mean(baseline_points)),
            intervention_point=float(np.mean(intervention_points)),
            effect_distribution=bootstrap_effects,
            confidence_level=confidence_level,
        )

    @staticmethod
    def _fit_linear_equation(
        features: np.ndarray,
        target: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        return fit_linear_equation(features, target)

    @staticmethod
    def _result(
        baseline: np.ndarray,
        intervention: np.ndarray,
        model_description: str,
        baseline_point: float | None = None,
        intervention_point: float | None = None,
        effect_distribution: np.ndarray | None = None,
        confidence_level: int = DEFAULT_CONFIDENCE_LEVEL,
    ) -> SimulationResult:
        baseline_mean = (
            float(np.mean(baseline)) if baseline_point is None else baseline_point
        )
        intervention_mean = (
            float(np.mean(intervention))
            if intervention_point is None
            else intervention_point
        )
        changes = intervention - baseline
        change = intervention_mean - baseline_mean
        percentage = (
            change / abs(baseline_mean) * 100
            if abs(baseline_mean) > 1e-12
            else 0.0
        )
        percentiles = CONFIDENCE_INTERVAL_PERCENTILES[confidence_level]
        baseline_lower, baseline_upper = np.percentile(baseline, percentiles)
        intervention_lower, intervention_upper = np.percentile(
            intervention, percentiles
        )
        lower, upper = np.percentile(changes, percentiles)
        effect_ci_lower = None
        effect_ci_upper = None
        effect_std_error = None
        n_bootstrap = None
        stored_effects = None
        if effect_distribution is not None:
            effect_ci_lower, effect_ci_upper = np.percentile(
                effect_distribution,
                percentiles,
            )
            effect_std_error = float(np.std(effect_distribution, ddof=1))
            n_bootstrap = len(effect_distribution)
            stored_effects = tuple(float(value) for value in effect_distribution)
        return SimulationResult(
            baseline_mean=baseline_mean,
            intervention_mean=intervention_mean,
            absolute_change=change,
            percentage_change=float(percentage),
            lower_interval=float(lower),
            upper_interval=float(upper),
            baseline_lower_interval=float(baseline_lower),
            baseline_upper_interval=float(baseline_upper),
            intervention_lower_interval=float(intervention_lower),
            intervention_upper_interval=float(intervention_upper),
            model_description=model_description,
            effect_ci_lower=(
                None if effect_ci_lower is None else float(effect_ci_lower)
            ),
            effect_ci_upper=(
                None if effect_ci_upper is None else float(effect_ci_upper)
            ),
            effect_std_error=effect_std_error,
            n_bootstrap=n_bootstrap,
            effect_distribution=stored_effects,
            confidence_level=confidence_level,
        )
