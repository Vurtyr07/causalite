import json
import math
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("The model returned an empty response.")

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("The model response is not valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("The model response must be a JSON object.")
    return parsed


def validate_interventions(
    parsed: dict[str, Any],
    available_columns: list[str],
    baseline_values: dict[str, float] | None = None,
) -> dict[str, float]:
    interventions = parsed.get("interventions")
    if interventions is None:
        interventions = parsed

    if not isinstance(interventions, dict):
        raise ValueError("Interventions must be a JSON object.")
    if not interventions:
        raise ValueError("At least one intervention is required.")

    validated = {}
    for variable, value in interventions.items():
        if variable not in available_columns:
            raise ValueError(f"Rejected unknown intervention variable: {variable}")
        if isinstance(value, dict):
            if set(value) == {"change_percent"}:
                change_percent = value["change_percent"]
                if (
                    isinstance(change_percent, bool)
                    or not isinstance(change_percent, (int, float))
                    or not math.isfinite(change_percent)
                    or baseline_values is None
                    or variable not in baseline_values
                ):
                    raise ValueError(f"Rejected invalid percent change for {variable}.")
                baseline = baseline_values[variable]
                if (
                    not isinstance(baseline, (int, float))
                    or not math.isfinite(baseline)
                    or baseline == 0
                ):
                    raise ValueError(f"Cannot apply a percent change to {variable}.")
                value = baseline * (1.0 + change_percent / 100.0)
            elif set(value) == {"value"}:
                value = value["value"]
            else:
                raise ValueError(f"Rejected invalid intervention format for {variable}.")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or abs(value) > 1e12
        ):
            raise ValueError(f"Rejected non-numeric value for {variable}.")
        validated[variable] = float(value)
    return validated
