from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.causal.inference_engine import estimate_linear_effect
from src.utils.constants import (
    DATA_SUBSET_FRACTION,
    DATA_SUBSET_MIN_CI_COVERAGE,
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_RANDOM_SEED,
    MIN_CAUSAL_ROWS,
    PLACEBO_P_VALUE_THRESHOLD,
    RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD,
    REFUTATION_RANDOM_CAUSE_PERCENTILE,
    REFUTATION_ITERATIONS,
)


@dataclass
class RefutationReport:
    test_name: str
    passed: bool
    statistic: float
    threshold: float
    interpretation: str


def _fit_treatment_coefficient(features: np.ndarray, outcome: np.ndarray) -> float:
    import statsmodels.api as sm

    design = sm.add_constant(features, has_constant="add")
    fitted = sm.OLS(outcome, design).fit()
    return float(fitted.params[1])


def run_refutation_suite(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str] | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    include_identifiers: bool = False,
) -> list[RefutationReport]:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Refutation tests require a non-empty DataFrame.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    if not isinstance(treatment, str) or not isinstance(outcome, str):
        raise ValueError("Treatment and outcome must be column names.")
    if treatment == outcome:
        raise ValueError("Treatment and outcome must be different variables.")
    missing_variables = {treatment, outcome} - set(data.columns)
    if missing_variables:
        raise ValueError(
            f"Treatment or outcome is missing from the dataset: "
            f"{sorted(missing_variables)}"
        )

    if isinstance(controls, str):
        raise ValueError("controls must be a list of variable names.")
    if controls is None:
        controls = []
    else:
        try:
            controls = list(controls)
        except TypeError as error:
            raise ValueError(
                "controls must be a list of variable names."
            ) from error
    if any(not isinstance(variable, str) for variable in controls):
        raise ValueError("Every adjustment control must be a column name.")
    if outcome in controls:
        raise ValueError("The outcome variable cannot also be an adjustment control.")
    missing_controls = set(controls) - set(data.columns)
    if missing_controls:
        raise ValueError(
            f"Adjustment controls are missing from the dataset: "
            f"{sorted(missing_controls)}"
        )

    feature_names = [treatment]
    feature_names.extend(
        variable
        for variable in controls
        if variable not in feature_names
    )
    modeling = data[feature_names + [outcome]].dropna()
    minimum_rows = math.ceil(MIN_CAUSAL_ROWS / DATA_SUBSET_FRACTION)
    if len(modeling) < minimum_rows:
        raise ValueError(
            f"At least {minimum_rows} complete rows are required for "
            f"{DATA_SUBSET_FRACTION:.0%} "
            "subset refits."
        )

    estimate = estimate_linear_effect(
        data,
        treatment,
        outcome,
        controls=controls,
        seed=int(seed),
        include_identifiers=include_identifiers,
    )
    if estimate.placebo_p_value is None:
        raise ValueError("The placebo treatment test did not produce a p-value.")

    modeling_values = modeling.to_numpy(dtype=float)
    if not np.isfinite(modeling_values).all():
        raise ValueError("Refutation test variables must contain only finite values.")
    if (
        estimate.standard_error is None
        or not np.isfinite(estimate.standard_error)
        or estimate.standard_error <= 0
    ):
        raise ValueError(
            "A positive full-sample standard error is required for stability checks."
        )
    if estimate.lower_ci is None or estimate.upper_ci is None:
        raise ValueError(
            "The full-sample estimate must include a confidence interval."
        )

    random_cause_rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), 1])
    )
    subset_rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), 2])
    )
    features = modeling[feature_names].to_numpy(dtype=float)
    outcome_values = modeling[outcome].to_numpy(dtype=float)

    placebo_p_value = estimate.placebo_p_value
    reports = [
        RefutationReport(
            test_name="Placebo treatment test",
            passed=placebo_p_value < PLACEBO_P_VALUE_THRESHOLD,
            statistic=placebo_p_value,
            threshold=PLACEBO_P_VALUE_THRESHOLD,
            interpretation=(
                "The observed treatment coefficient is more extreme than the "
                "seeded permuted-treatment null."
                if placebo_p_value < PLACEBO_P_VALUE_THRESHOLD
                else "The observed treatment coefficient is not clearly "
                "distinguished from the permuted-treatment null."
            ),
        )
    ]

    absolute_changes = np.empty(REFUTATION_ITERATIONS, dtype=float)
    for iteration in range(REFUTATION_ITERATIONS):
        random_control = random_cause_rng.normal(0.0, 1.0, size=len(modeling))
        augmented_features = np.column_stack((features, random_control))
        changed_estimate = _fit_treatment_coefficient(
            augmented_features,
            outcome_values,
        )
        absolute_changes[iteration] = (
            abs(changed_estimate - estimate.estimate) / estimate.standard_error
        )
    random_common_cause_statistic = float(
        np.percentile(absolute_changes, REFUTATION_RANDOM_CAUSE_PERCENTILE)
    )
    random_common_cause_passed = (
        random_common_cause_statistic
        <= RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD
    )
    reports.append(
        RefutationReport(
            test_name="Random common cause test",
            passed=random_common_cause_passed,
            statistic=random_common_cause_statistic,
            threshold=RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD,
            interpretation=(
                f"Across {REFUTATION_ITERATIONS} seeded random N(0,1) controls, "
                f"the P{REFUTATION_RANDOM_CAUSE_PERCENTILE} "
                "absolute treatment-effect change was "
                f"{random_common_cause_statistic:.3f} full-sample standard errors; "
                f"the stability threshold is "
                f"{RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD:.1f}."
            ),
        )
    )

    subset_size = int(len(modeling) * DATA_SUBSET_FRACTION)
    if subset_size < MIN_CAUSAL_ROWS:
        raise ValueError(
            f"Each {DATA_SUBSET_FRACTION:.0%} subset must contain at least "
            f"{MIN_CAUSAL_ROWS} complete rows."
        )
    covered = 0
    for _ in range(REFUTATION_ITERATIONS):
        indices = subset_rng.choice(len(modeling), size=subset_size, replace=False)
        subset_features = features[indices]
        subset_outcome = outcome_values[indices]
        subset_estimate = _fit_treatment_coefficient(
            subset_features,
            subset_outcome,
        )
        covered += (
            estimate.lower_ci <= subset_estimate <= estimate.upper_ci
        )
    subset_coverage = covered / REFUTATION_ITERATIONS
    subset_passed = subset_coverage >= DATA_SUBSET_MIN_CI_COVERAGE
    reports.append(
        RefutationReport(
            test_name="Data subset stability test",
            passed=subset_passed,
            statistic=subset_coverage,
            threshold=DATA_SUBSET_MIN_CI_COVERAGE,
            interpretation=(
                f"{covered} of {REFUTATION_ITERATIONS} random "
                f"{DATA_SUBSET_FRACTION:.0%} subsets had estimates inside the "
                f"full-sample {DEFAULT_CONFIDENCE_LEVEL}% confidence interval; "
                f"the minimum coverage threshold is "
                f"{DATA_SUBSET_MIN_CI_COVERAGE:.0%}."
            ),
        )
    )
    return reports
