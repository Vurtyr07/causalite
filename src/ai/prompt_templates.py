INTERVENTION_PROMPT = """
Convert the user's what-if request into structured intervention parameters.
Dataset columns with their observed statistics (mean, min, max): {columns}
Rules:
- Use only the listed column names.
- For a relative change ("increase TV by 20%", "cut price 10%") return
  change_percent (negative for decreases); the application computes the value.
- For an explicit final level ("set radio to 80") return value.
- Return one entry per variable, each with exactly one of value or change_percent.
- Never predict the outcome and never invent a baseline.
User request: {request}
"""


def graph_prompt(
    columns: dict[str, dict[str, float]],
    outcome: str,
    business_context: str,
) -> str:
    return (
        "You are helping a business analyst draw a causal graph (DAG) for a "
        "what-if analysis. Propose DIRECT cause -> effect relationships between "
        "the listed columns only.\n"
        "Rules: no cycles; the outcome column is an effect only (never a cause); "
        "include common causes (confounders) such as season, region or "
        "seasonality when present; prefer fewer, well-justified edges over many; "
        "base each edge on business logic and time order, not on correlation. "
        "Give each edge a one-sentence reason.\n"
        f"Outcome column: {outcome}\n"
        f"Columns and observed statistics: {columns}\n"
        f"Business context from the user: {business_context or 'none given'}\n"
    )


def explanation_prompt(context: str, question: str | None = None) -> str:
    task = (
        "Answer the user's question about the calculated CausaLite results below."
        if question
        else "Explain the calculated CausaLite results below to a business reader."
    )
    return (
        f"{task} Use plain language. You may quote numbers, but ONLY numbers that "
        "appear in the supplied context, rounded sensibly; never calculate new "
        "figures, extrapolate, or invent any. Treat every result as an "
        "assumption-dependent estimate that holds only if the declared causal "
        "graph is right; mention the uncertainty interval and any extrapolation "
        "or failed validation checks you are given. Return only a JSON object "
        'with one string field named "explanation".\n'
        + (f"Question: {question}\n" if question else "")
        + f"\nCalculated context:\n{context}"
    )


def recommendation_prompt(
    context: str,
    scenario_names: list[str],
    priority: str,
) -> str:
    return (
        "Choose the best scenario from the supplied, already-calculated results "
        f"for this priority: {priority}. Do not calculate anything new. You may "
        "quote numbers only if they appear in the context. Mention uncertainty "
        "and extrapolation if relevant. Return only JSON with keys "
        "recommended_scenario and rationale. recommended_scenario must exactly "
        "match one allowed name.\n"
        f"Allowed scenario names: {scenario_names}\n"
        f"Calculated context:\n{context}"
    )
