from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from src.data.preprocessing import detect_identifier_columns
from src.utils.constants import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_RANDOM_SEED,
    MIN_CAUSAL_ROWS,
    PLACEBO_PERMUTATIONS,
    PLACEBO_P_VALUE_THRESHOLD,
)


@dataclass
class CausalEstimate:
    treatment: str
    outcome: str
    method: str
    estimate: float
    lower_ci: float | None
    upper_ci: float | None
    refutation_estimate: float
    refutation_passed: bool
    limitations: str
    standard_error: float | None = None
    p_value: float | None = None
    placebo_mean: float | None = None
    placebo_std: float | None = None
    placebo_p_value: float | None = None


@dataclass
class DoWhyEstimate:
    treatment: str
    outcome: str
    method: str
    estimate: float
    estimand: str
    limitations: str


def estimate_dowhy_effect(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    treatment: str,
    outcome: str,
    include_identifiers: bool = False,
) -> DoWhyEstimate:
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("DoWhy estimation requires a directed acyclic graph.")
    if treatment not in graph or outcome not in graph:
        raise ValueError("Treatment and outcome must both be present in the DAG.")
    if treatment == outcome:
        raise ValueError("Treatment and outcome must be different variables.")
    if not nx.has_path(graph, treatment, outcome):
        raise ValueError(
            f"The declared DAG has no directed path from {treatment} to {outcome}."
        )
    identifiers = detect_identifier_columns(data)
    if not include_identifiers:
        excluded = set(graph.nodes).intersection(identifiers)
        if excluded:
            details = "; ".join(
                f"{variable}: {identifiers[variable]}"
                for variable in sorted(excluded)
            )
            raise ValueError(
                "Identifier variables are excluded from DoWhy estimation by "
                f"default: {details} Enable the explicit identifier override to include them."
            )
    variables = list(graph.nodes)
    missing = set(variables) - set(data.columns)
    if missing:
        raise ValueError(f"DAG variables are missing from the dataset: {sorted(missing)}")
    non_numeric = set(variables) - set(
        data.select_dtypes(include="number").columns
    )
    if non_numeric:
        raise ValueError(
            f"DoWhy linear estimation requires numeric DAG variables: {sorted(non_numeric)}"
        )
    modeling_data = data.loc[:, variables].dropna()
    if len(modeling_data) < MIN_CAUSAL_ROWS:
        raise ValueError(
            f"At least {MIN_CAUSAL_ROWS} complete rows are required for DoWhy estimation."
        )

    def quote_dot(value: object) -> str:
        return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'

    nodes = "; ".join(quote_dot(node) for node in graph.nodes)
    edges = "; ".join(
        f"{quote_dot(source)} -> {quote_dot(target)}"
        for source, target in graph.edges
    )
    dot_graph = f"digraph {{ {nodes}; {edges}; }}"
    from dowhy import CausalModel

    causal_model = CausalModel(
        data=modeling_data,
        treatment=treatment,
        outcome=outcome,
        graph=dot_graph,
        proceed_when_unidentifiable=False,
    )
    identified_estimand = causal_model.identify_effect()
    estimate = causal_model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
    )
    return DoWhyEstimate(
        treatment=treatment,
        outcome=outcome,
        method="DoWhy backdoor linear regression",
        estimate=float(estimate.value),
        estimand=str(identified_estimand),
        limitations=(
            "This estimate is conditional on the declared DAG, the chosen "
            "backdoor adjustment set, no unmeasured confounding, and the "
            "linear-regression estimator. It is not proof of causality."
        ),
    )


def estimate_linear_effect(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str] | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    include_identifiers: bool = False,
) -> CausalEstimate:
    controls = controls or []
    if treatment not in data or outcome not in data:
        raise ValueError("Treatment or outcome is missing from the dataset.")
    identifiers = detect_identifier_columns(data)
    if not include_identifiers:
        if treatment in identifiers:
            raise ValueError(
                f"{treatment} is excluded as an identifier: {identifiers[treatment]}"
            )
        if outcome in identifiers:
            raise ValueError(
                f"{outcome} is excluded as an identifier: {identifiers[outcome]}"
            )
        excluded_controls = set(controls).intersection(identifiers)
        if excluded_controls:
            details = "; ".join(
                f"{variable}: {identifiers[variable]}"
                for variable in sorted(excluded_controls)
            )
            raise ValueError(
                "Identifier controls are excluded by default: "
                f"{details} Enable the explicit identifier override to include them."
            )
    feature_names = [treatment]
    feature_names.extend(
        column
        for column in controls
        if column in data and column not in feature_names
    )
    for column in feature_names + [outcome]:
        if column not in data.select_dtypes(include="number").columns:
            raise ValueError(f"{column} must be numeric for linear effect estimation.")

    modeling = data[feature_names + [outcome]].dropna()
    if len(modeling) < MIN_CAUSAL_ROWS:
        raise ValueError(
            f"At least {MIN_CAUSAL_ROWS} complete rows are required."
        )

    import statsmodels.api as sm

    design = sm.add_constant(modeling[feature_names], has_constant="add")
    model = sm.OLS(modeling[outcome], design).fit()
    estimate = float(model.params[treatment])
    standard_error = float(model.bse[treatment])
    lower_ci, upper_ci = (
        float(bound)
        for bound in model.conf_int(
            alpha=1.0 - DEFAULT_CONFIDENCE_LEVEL / 100.0
        ).loc[treatment]
    )
    p_value = float(model.pvalues[treatment])

    rng = np.random.default_rng(seed)
    placebo_estimates = np.empty(PLACEBO_PERMUTATIONS, dtype=float)
    for index in range(PLACEBO_PERMUTATIONS):
        placebo_features = modeling[feature_names].copy()
        placebo_features[treatment] = rng.permutation(
            modeling[treatment].to_numpy()
        )
        placebo_design = sm.add_constant(
            placebo_features,
            has_constant="add",
        )
        placebo_model = sm.OLS(modeling[outcome], placebo_design).fit()
        placebo_estimates[index] = float(placebo_model.params[treatment])

    placebo_mean = float(np.mean(placebo_estimates))
    placebo_std = float(np.std(placebo_estimates, ddof=1))
    placebo_p_value = float(
        (1 + np.count_nonzero(np.abs(placebo_estimates) >= abs(estimate)))
        / (PLACEBO_PERMUTATIONS + 1)
    )
    passed = placebo_p_value < PLACEBO_P_VALUE_THRESHOLD

    return CausalEstimate(
        treatment=treatment,
        outcome=outcome,
        method="Linear regression with declared adjustment variables",
        estimate=estimate,
        lower_ci=lower_ci,
        upper_ci=upper_ci,
        refutation_estimate=placebo_mean,
        refutation_passed=passed,
        limitations=(
            "Assumption-dependent estimate. It does not prove causality; validity "
            "depends on correct variable definitions, the DAG, no unmeasured "
            "confounding, and approximately linear relationships. The placebo "
            f"p-value compares the observed coefficient with "
            f"{PLACEBO_PERMUTATIONS} seeded treatment-permutation coefficients."
        ),
        standard_error=standard_error,
        p_value=p_value,
        placebo_mean=placebo_mean,
        placebo_std=placebo_std,
        placebo_p_value=placebo_p_value,
    )
