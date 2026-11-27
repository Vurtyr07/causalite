import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data.preprocessing import eligible_numeric_columns


def correlation_chart(
    data: pd.DataFrame,
    include_identifiers: bool = False,
):
    variables = eligible_numeric_columns(data, include_identifiers)
    numeric = data[variables]
    if numeric.shape[1] < 2:
        return go.Figure()
    return px.imshow(
        numeric.corr(),
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Numeric Correlation Matrix",
    )


def scenario_chart(comparison: pd.DataFrame):
    if comparison.empty:
        return go.Figure()
    outcome_column = next(
        (
            column
            for column in comparison.columns
            if column.startswith("Predicted ")
        ),
        "Intervention Outcome",
    )
    outcome = outcome_column.removeprefix("Predicted ")
    lower_column = next(
        (
            column
            for column in comparison.columns
            if column.startswith(f"{outcome} Lower ")
        ),
        None,
    )
    upper_column = next(
        (
            column
            for column in comparison.columns
            if column.startswith(f"{outcome} Upper ")
        ),
        None,
    )
    error_y = None
    if lower_column is not None and upper_column is not None:
        error_y = {
            "type": "data",
            "symmetric": False,
            "array": (
                comparison[upper_column] - comparison[outcome_column]
            ).fillna(0).clip(lower=0),
            "arrayminus": (
                comparison[outcome_column] - comparison[lower_column]
            ).fillna(0).clip(lower=0),
            "visible": True,
        }
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=comparison["Scenario"],
            y=comparison[outcome_column],
            error_y=error_y,
            name=f"Predicted {outcome}",
            marker_color="#4C78A8",
        )
    )
    figure.update_layout(
        title="Scenario Outcome Comparison",
        xaxis_title="Scenario",
        yaxis_title=f"Predicted {outcome}",
        template="plotly_white",
    )
    return figure
