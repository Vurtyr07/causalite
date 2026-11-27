import pytest

from src.causal.refutation import RefutationReport, run_refutation_suite
from tests.synthetic import generate_synthetic_data
from src.utils.constants import (
    DATA_SUBSET_MIN_CI_COVERAGE,
    PLACEBO_P_VALUE_THRESHOLD,
    RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD,
)


def test_refutation_suite_is_reproducible_and_passes_known_synthetic_data():
    data = generate_synthetic_data(rows=2000, seed=42)
    reports = run_refutation_suite(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["Seasonality"],
        seed=42,
    )
    repeated = run_refutation_suite(
        data,
        treatment="TV",
        outcome="Sales",
        controls=["Seasonality"],
        seed=42,
    )

    assert reports == repeated
    assert len(reports) == 3
    assert all(isinstance(report, RefutationReport) for report in reports)
    assert all(report.passed for report in reports)
    assert reports[0].statistic < PLACEBO_P_VALUE_THRESHOLD
    assert reports[0].threshold == PLACEBO_P_VALUE_THRESHOLD
    assert reports[1].statistic <= RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD
    assert reports[1].threshold == RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD
    assert reports[2].statistic >= DATA_SUBSET_MIN_CI_COVERAGE
    assert reports[2].threshold == DATA_SUBSET_MIN_CI_COVERAGE


def test_refutation_suite_rejects_invalid_inputs():
    data = generate_synthetic_data(rows=200, seed=42)

    with pytest.raises(ValueError, match="different variables"):
        run_refutation_suite(data, "TV", "TV", controls=["Seasonality"])
    with pytest.raises(ValueError, match="missing from the dataset"):
        run_refutation_suite(
            data,
            "TV",
            "Sales",
            controls=["not_a_column"],
        )
    with pytest.raises(ValueError, match="At least 38 complete rows"):
        run_refutation_suite(
            data.iloc[:35],
            "TV",
            "Sales",
            controls=["Seasonality"],
        )
    with pytest.raises(ValueError, match="seed must be an integer"):
        run_refutation_suite(
            data,
            "TV",
            "Sales",
            controls=["Seasonality"],
            seed=True,
        )
