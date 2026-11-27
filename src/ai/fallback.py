"""Deterministic plain-language summaries built only from calculated values.

Used when Gemini is offline, out of quota, or returns text that cites numbers
that were not in the calculated results. No model is involved.
"""

import json


def _fmt(value: object) -> str:
    return f"{value:,.2f}" if isinstance(value, (int, float)) else "n/a"


def template_explanation(context: str | dict) -> str:
    data = json.loads(context) if isinstance(context, str) else context
    outcome = data.get("outcome") or "the outcome"
    scenarios = data.get("calculated_scenarios") or []
    if not scenarios:
        return "No calculated scenarios are available to summarise yet."
    lines = []
    for scenario in scenarios:
        name = scenario.get("scenario", "Scenario")
        changes = ", ".join(
            f"{variable} to {_fmt(value)}"
            for variable, value in (scenario.get("interventions") or {}).items()
        ) or "no change"
        direction = (
            "raises" if (scenario.get("absolute_change") or 0) > 0
            else "lowers" if (scenario.get("absolute_change") or 0) < 0
            else "does not change"
        )
        lines.append(
            f"{name}: setting {changes} {direction} {outcome} from "
            f"{_fmt(scenario.get('baseline_outcome'))} to "
            f"{_fmt(scenario.get('intervention_outcome'))} "
            f"(change {_fmt(scenario.get('absolute_change'))}, "
            f"{_fmt(scenario.get('percentage_change'))}%; simulation interval "
            f"{_fmt(scenario.get('lower_interval'))} to "
            f"{_fmt(scenario.get('upper_interval'))})."
        )
    lines.append(
        "These figures are assumption-dependent: they hold only if the causal "
        "graph is right and there is no unmeasured confounding."
    )
    return "\n\n".join(lines)
