from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.causal.graph_builder import validate_dag
from src.utils.constants import DEFAULT_RANDOM_SEED, MIN_CAUSAL_ROWS


LINEAR_TRANSFORM = "linear"
LOG1P_TRANSFORM = "log1p"
SUPPORTED_TRANSFORMS = (LINEAR_TRANSFORM, LOG1P_TRANSFORM)
N_TRANSFORM_CV_SPLITS = 5


@dataclass(frozen=True)
class TransformComparison:
    variable: str
    outcome: str
    linear_rmse_mean: float
    linear_rmse_std: float
    log1p_rmse_mean: float
    log1p_rmse_std: float
    mean_rmse_improvement: float
    improvement_threshold: float
    recommendation: str
    observed_min: float
    observed_max: float
    response_curve: pd.DataFrame


def apply_transform(values, transform: str = LINEAR_TRANSFORM) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Transformation inputs must contain only finite values.")
    if transform == LINEAR_TRANSFORM:
        return values
    if transform == LOG1P_TRANSFORM:
        if np.any(values <= -1):
            raise ValueError("log1p transformation requires values greater than -1.")
        return np.log1p(values)
    raise ValueError(f"Unknown transformation: {transform}")


def normalize_transformations(
    transformations: Mapping[str, str] | None,
    variables,
) -> dict[str, str]:
    if transformations is None:
        return {}
    if not isinstance(transformations, Mapping):
        raise ValueError("Transformations must map variables to transform names.")
    unsupported_variables = set(transformations) - set(variables)
    if unsupported_variables:
        raise ValueError(
            "Transformations reference variables outside the causal graph: "
            f"{sorted(unsupported_variables)}"
        )
    normalized = {}
    for variable, transform in transformations.items():
        if transform not in SUPPORTED_TRANSFORMS:
            raise ValueError(
                f"Unknown transformation for {variable}: {transform}."
            )
        if transform != LINEAR_TRANSFORM:
            normalized[variable] = transform
    return normalized


def fit_linear_equation(
    features: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    design = np.column_stack((np.ones(len(target)), features))
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ coefficients
    return float(coefficients[0]), coefficients[1:], residuals


def transform_feature_matrix(
    features: np.ndarray,
    parents: list[str],
    transformations: Mapping[str, str] | None = None,
) -> np.ndarray:
    transformations = transformations or {}
    return np.column_stack(
        [
            apply_transform(
                features[:, index],
                transformations.get(parent, LINEAR_TRANSFORM),
            )
            for index, parent in enumerate(parents)
        ]
    )


def _features(
    rows: pd.DataFrame,
    parents: list[str],
    transformed_variable: str | None,
    transform: str,
) -> np.ndarray:
    transformations = (
        {transformed_variable: transform}
        if transformed_variable is not None
        else {}
    )
    return transform_feature_matrix(
        rows[parents].to_numpy(dtype=float),
        parents,
        transformations,
    )


def _fold_rmse(
    rows: pd.DataFrame,
    parents: list[str],
    outcome: str,
    transformed_variable: str | None,
    transform: str,
    splitter: KFold,
) -> np.ndarray:
    errors = []
    for train_indices, test_indices in splitter.split(rows):
        train_rows = rows.iloc[train_indices]
        test_rows = rows.iloc[test_indices]
        intercept, coefficients, _ = fit_linear_equation(
            _features(train_rows, parents, transformed_variable, transform),
            train_rows[outcome].to_numpy(dtype=float),
        )
        predictions = intercept + (
            _features(test_rows, parents, transformed_variable, transform)
            @ coefficients
        )
        residuals = test_rows[outcome].to_numpy(dtype=float) - predictions
        errors.append(float(np.sqrt(np.mean(residuals**2))))
    return np.asarray(errors, dtype=float)


def compare_transforms(
    data: pd.DataFrame,
    graph: nx.DiGraph,
    outcome: str,
    variable: str,
) -> TransformComparison:
    valid, message = validate_dag(graph)
    if not valid:
        raise ValueError(message)
    if outcome not in graph or outcome not in data.columns:
        raise ValueError(f"Unknown outcome variable: {outcome}.")
    if variable not in graph or variable not in data.columns:
        raise ValueError(f"Unknown transformation variable: {variable}.")
    parents = list(graph.predecessors(outcome))
    if variable not in parents:
        raise ValueError(
            f"{variable} must be a direct parent of {outcome} to compare "
            "outcome-equation transformations."
        )
    if not set(parents + [outcome]).issubset(
        data.select_dtypes(include="number").columns
    ):
        raise ValueError("All outcome-equation variables must be numeric.")

    rows = data.loc[:, [*parents, outcome]].dropna().astype(float)
    if len(rows) < MIN_CAUSAL_ROWS:
        raise ValueError(
            f"At least {MIN_CAUSAL_ROWS} complete rows are required to compare transformations."
        )
    variable_values = rows[variable].to_numpy(dtype=float)
    apply_transform(variable_values, LOG1P_TRANSFORM)

    splitter = KFold(
        n_splits=N_TRANSFORM_CV_SPLITS,
        shuffle=True,
        random_state=DEFAULT_RANDOM_SEED,
    )
    linear_fold_rmse = _fold_rmse(
        rows,
        parents,
        outcome,
        None,
        LINEAR_TRANSFORM,
        splitter,
    )
    log1p_fold_rmse = _fold_rmse(
        rows,
        parents,
        outcome,
        variable,
        LOG1P_TRANSFORM,
        splitter,
    )
    fold_improvements = linear_fold_rmse - log1p_fold_rmse
    mean_improvement = float(np.mean(fold_improvements))
    improvement_threshold = float(np.std(fold_improvements, ddof=1))
    recommendation = (
        LOG1P_TRANSFORM
        if mean_improvement > improvement_threshold
        else LINEAR_TRANSFORM
    )

    observed_min = float(np.min(variable_values))
    observed_max = float(np.max(variable_values))
    curve_values = np.linspace(observed_min, observed_max, 100)
    other_parent_means = rows[parents].mean().to_dict()
    response_curve = pd.DataFrame({"value": curve_values})
    for transform in (LINEAR_TRANSFORM, LOG1P_TRANSFORM):
        fit_features = _features(
            rows,
            parents,
            variable if transform == LOG1P_TRANSFORM else None,
            transform,
        )
        intercept, coefficients, _ = fit_linear_equation(
            fit_features,
            rows[outcome].to_numpy(dtype=float),
        )
        curve_frame = pd.DataFrame(
            {
                parent: np.full_like(curve_values, other_parent_means[parent])
                for parent in parents
            }
        )
        curve_frame[variable] = curve_values
        predictions = intercept + (
            _features(
                curve_frame,
                parents,
                variable if transform == LOG1P_TRANSFORM else None,
                transform,
            )
            @ coefficients
        )
        response_curve[transform] = predictions

    return TransformComparison(
        variable=variable,
        outcome=outcome,
        linear_rmse_mean=float(np.mean(linear_fold_rmse)),
        linear_rmse_std=float(np.std(linear_fold_rmse, ddof=1)),
        log1p_rmse_mean=float(np.mean(log1p_fold_rmse)),
        log1p_rmse_std=float(np.std(log1p_fold_rmse, ddof=1)),
        mean_rmse_improvement=mean_improvement,
        improvement_threshold=improvement_threshold,
        recommendation=recommendation,
        observed_min=observed_min,
        observed_max=observed_max,
        response_curve=response_curve,
    )
