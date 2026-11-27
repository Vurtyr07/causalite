import math

import pandas as pd

from src.data.preprocessing import detect_identifier_columns


def validate_numeric_intervention(
    data: pd.DataFrame,
    variable: str,
    value: float,
    include_identifiers: bool = False,
) -> tuple[bool, str]:
    if variable not in data.columns:
        return False, f"Unknown variable: {variable}"
    if variable not in data.select_dtypes(include="number").columns:
        return False, f"{variable} is not numeric."
    if not include_identifiers:
        identifier_reason = detect_identifier_columns(data).get(variable)
        if identifier_reason:
            return (
                False,
                f"{variable} is excluded as a likely identifier: "
                f"{identifier_reason} Enable the explicit identifier override "
                "to include it.",
            )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False, f"{variable} must have a numeric value."
    if pd.isna(value) or not math.isfinite(value):
        return False, f"{variable} cannot be missing."
    if abs(float(value)) > 1e12:
        return False, f"{variable} intervention is outside the supported range."
    return True, "Valid intervention."
