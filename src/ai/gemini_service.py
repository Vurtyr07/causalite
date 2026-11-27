import hashlib
import json
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from numbers import Real

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - exercised only without the SDK
    genai = None
    genai_types = None

from src.ai.fallback import template_explanation
from src.ai.grounding import ungrounded_numbers
from src.ai.prompt_templates import (
    INTERVENTION_PROMPT,
    explanation_prompt,
    graph_prompt,
    recommendation_prompt,
)
from src.ai.response_parser import parse_json_object, validate_interventions
from src.utils.constants import (
    DEFAULT_GEMINI_FALLBACKS,
    DEFAULT_GEMINI_MODEL,
    GEMINI_CACHE_SIZE,
    GEMINI_MAX_RATE_LIMIT_WAIT_SECONDS,
    GEMINI_REQUEST_TIMEOUT_MS,
    GEMINI_TRANSIENT_HTTP_STATUSES,
)


class GeminiError(RuntimeError):
    """A Gemini failure with a machine-readable ``kind`` and a safe message."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


_OFFLINE_MESSAGE = "Gemini is unavailable; using offline mode."
_MESSAGES = {
    "auth": (
        "Gemini rejected the API key. Check GEMINI_API_KEY (a free key can be "
        "created at https://aistudio.google.com/apikey)."
    ),
    "model": (
        "None of the configured Gemini models were found. Set GEMINI_MODEL to a "
        "model listed in Google AI Studio."
    ),
    "quota": (
        "The Gemini free-tier quota is exhausted for the configured models. "
        "Per-minute limits clear in under a minute; daily limits reset at "
        "midnight Pacific time."
    ),
    "network": "Could not reach Gemini. Check your internet connection and retry.",
    "other": (
        "Gemini request failed. Check the model, API configuration, and "
        "network, then try again."
    ),
}

_SCENARIO_TEXT_FIELDS = ("scenario", "estimate_type", "outcome", "extrapolation")
_SCENARIO_NUMBER_FIELDS = (
    "baseline_outcome",
    "intervention_outcome",
    "absolute_change",
    "percentage_change",
    "lower_interval",
    "upper_interval",
    "effect_ci_lower",
    "effect_ci_upper",
    "intervention_magnitude",
)

_cache: "OrderedDict[str, str]" = OrderedDict()


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def build_context(
    dataset_columns: Sequence[str],
    baseline_values: Mapping[str, object] | None = None,
    calculated_scenarios: Sequence[Mapping[str, object]] = (),
    graph_edges: Sequence[Sequence[str]] = (),
    assumptions: Sequence[str] = (),
    outcome: str | None = None,
    confidence_level: int | None = None,
    validation_checks: Sequence[Mapping[str, object]] = (),
) -> str:
    """Serialize only column names and computed summaries for Gemini.

    Raw dataset rows are never included.
    """
    if isinstance(dataset_columns, str) or not all(
        isinstance(column, str) for column in dataset_columns
    ):
        raise ValueError("Dataset columns must be a sequence of names.")
    columns = list(dict.fromkeys(dataset_columns))

    safe_baselines = {}
    for column, value in (baseline_values or {}).items():
        number = _finite_number(value)
        if column in columns and number is not None:
            safe_baselines[column] = number

    safe_scenarios = []
    for scenario in calculated_scenarios:
        if not isinstance(scenario, Mapping):
            raise ValueError("Calculated scenario summaries must be mappings.")
        safe_scenario = {}
        for field in _SCENARIO_TEXT_FIELDS:
            value = scenario.get(field)
            if isinstance(value, str):
                safe_scenario[field] = value
        for field in _SCENARIO_NUMBER_FIELDS:
            if field not in scenario:
                continue
            value = scenario[field]
            number = _finite_number(value)
            if value is None or number is not None:
                safe_scenario[field] = number
        interventions = scenario.get("interventions")
        if isinstance(interventions, Mapping):
            safe_scenario["interventions"] = {
                column: number
                for column, value in interventions.items()
                if column in columns
                and (number := _finite_number(value)) is not None
            }
        safe_scenarios.append(safe_scenario)

    safe_edges = []
    for edge in graph_edges:
        if (
            isinstance(edge, str)
            or len(edge) != 2
            or not all(isinstance(node, str) for node in edge)
        ):
            raise ValueError("Causal graph edges must be pairs of column names.")
        if edge[0] in columns and edge[1] in columns:
            safe_edges.append([edge[0], edge[1]])

    if isinstance(assumptions, str) or not all(
        isinstance(assumption, str) for assumption in assumptions
    ):
        raise ValueError("Assumptions must be a sequence of text descriptions.")

    safe_checks = []
    for check in validation_checks:
        if not isinstance(check, Mapping):
            raise ValueError("Validation checks must be mappings.")
        name = check.get("test")
        passed = check.get("passed")
        if isinstance(name, str) and isinstance(passed, bool):
            safe_checks.append({"test": name, "passed": passed})

    payload = {
        "dataset_columns": columns,
        "baseline_values": safe_baselines,
        "calculated_scenarios": safe_scenarios,
        "causal_graph_edges": safe_edges,
        "assumptions": list(assumptions),
        "validation_checks": safe_checks,
    }
    if isinstance(outcome, str) and outcome in columns:
        payload["outcome"] = outcome
    level = _finite_number(confidence_level)
    if level is not None:
        payload["confidence_level_percent"] = level
    return json.dumps(payload, allow_nan=False, sort_keys=True)


def _safe_context(context: str) -> str:
    parsed = parse_json_object(context)
    required = {
        "dataset_columns",
        "baseline_values",
        "calculated_scenarios",
        "causal_graph_edges",
        "assumptions",
    }
    if not required.issubset(parsed):
        raise ValueError("Gemini context must be created with build_context().")
    return build_context(
        dataset_columns=parsed["dataset_columns"],
        baseline_values=parsed["baseline_values"],
        calculated_scenarios=parsed["calculated_scenarios"],
        graph_edges=parsed["causal_graph_edges"],
        assumptions=parsed["assumptions"],
        outcome=parsed.get("outcome"),
        confidence_level=parsed.get("confidence_level_percent"),
        validation_checks=parsed.get("validation_checks", []),
    )


def _streamlit_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _setting(name: str) -> str | None:
    value = _streamlit_secret(name) or os.getenv(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _error_text(exc: Exception) -> str:
    return " ".join(
        str(part)
        for part in (
            getattr(exc, "status", ""),
            getattr(exc, "message", ""),
            getattr(exc, "details", ""),
        )
    )


def _classify(exc: Exception) -> str:
    code = getattr(exc, "code", None)
    text = _error_text(exc).lower()
    if code == 404 or ("not_found" in text and "model" in text):
        return "model"
    if code == 429 or "resource_exhausted" in text:
        return "quota"
    if (
        code in (401, 403)
        or "api key not valid" in text
        or "api_key_invalid" in text
        or "permission_denied" in text
    ):
        return "auth"
    if code in GEMINI_TRANSIENT_HTTP_STATUSES:
        return "transient"
    return "other"


def _retry_delay_seconds(exc: Exception) -> tuple[float | None, bool]:
    """Return (suggested wait, is_daily_quota) parsed from a 429 error."""
    text = _error_text(exc)
    daily = bool(re.search(r"perday|per_day|daily", text, flags=re.IGNORECASE))
    match = re.search(
        r"retry(?:Delay)?\W{0,6}(\d+(?:\.\d+)?)\s*s", text, flags=re.IGNORECASE
    )
    return (float(match.group(1)) if match else None), daily


class GeminiService:
    def __init__(self):
        load_dotenv()
        self.api_key = _setting("GEMINI_API_KEY")
        primary = _setting("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        configured_fallbacks = (
            _setting("GEMINI_MODEL_FALLBACKS")
            or _setting("GEMINI_FALLBACK_MODELS")
        )
        fallbacks = (
            [item.strip() for item in configured_fallbacks.split(",") if item.strip()]
            if configured_fallbacks is not None
            else list(DEFAULT_GEMINI_FALLBACKS)
        )
        self.model = primary
        self.models = list(dict.fromkeys([primary, *fallbacks]))
        self.last_model_used: str | None = None
        self._last_cache_key: str | None = None
        self.online = bool(
            self.api_key and genai is not None and genai_types is not None
        )

    # ------------------------------------------------------------------ core
    def _generate_json(
        self,
        prompt: str,
        response_json_schema: dict[str, object],
    ) -> dict:
        """Call Gemini, returning the parsed JSON object it produced."""
        if not self.online:
            raise RuntimeError(_OFFLINE_MESSAGE)
        try:
            from google.genai.errors import APIError
            import httpx
        except ImportError as exc:
            raise RuntimeError("The Google GenAI SDK is unavailable.") from exc

        safe_prompt = prompt.replace(self.api_key, "[REDACTED]")
        cache_key = hashlib.sha256(
            json.dumps(
                [self.models, safe_prompt, response_json_schema], sort_keys=True
            ).encode()
        ).hexdigest()
        self._last_cache_key = cache_key
        if cache_key in _cache:
            _cache.move_to_end(cache_key)
            return parse_json_object(_cache[cache_key])

        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=response_json_schema,
        )
        try:
            client = genai.Client(
                api_key=self.api_key,
                http_options=genai_types.HttpOptions(
                    timeout=GEMINI_REQUEST_TIMEOUT_MS,
                    retry_options=genai_types.HttpRetryOptions(attempts=1),
                ),
            )
        except (APIError, httpx.TransportError, OSError, TimeoutError):
            raise GeminiError("network", _MESSAGES["network"]) from None

        last_kind = "other"
        try:
            for model in self.models:
                text, kind = self._call_model(
                    client, model, safe_prompt, config, APIError, httpx
                )
                if text is not None:
                    parsed = parse_json_object(text)  # ValueError if malformed
                    self.last_model_used = model
                    _cache[cache_key] = text
                    while len(_cache) > GEMINI_CACHE_SIZE:
                        _cache.popitem(last=False)
                    return parsed
                last_kind = kind
                if kind in {"auth", "network", "other"}:
                    break  # another model will not fix these
        finally:
            client.close()
        raise GeminiError(last_kind, _MESSAGES.get(last_kind, _MESSAGES["other"]))

    def _reject(self, error: ValueError):
        """Do not cache a response that failed validation, then re-raise."""
        _cache.pop(self._last_cache_key, None)
        raise error

    @staticmethod
    def _call_model(client, model, prompt, config, APIError, httpx):
        """Try one model. Returns (text, None) or (None, failure_kind)."""
        waited_for_rate_limit = False
        transport_retried = False
        attempts = 0
        while attempts < 4:
            attempts += 1
            try:
                response = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    return None, "other"
                return text, None
            except APIError as exc:
                kind = _classify(exc)
                if kind == "quota":
                    delay, daily = _retry_delay_seconds(exc)
                    if (
                        not daily
                        and not waited_for_rate_limit
                        and delay is not None
                        and delay <= GEMINI_MAX_RATE_LIMIT_WAIT_SECONDS
                    ):
                        waited_for_rate_limit = True
                        time.sleep(delay + 0.5)
                        continue
                    return None, "quota"
                if kind == "transient" and attempts == 1:
                    time.sleep(0.25)
                    continue
                return None, kind
            except (httpx.TransportError, OSError, TimeoutError):
                if not transport_retried:
                    transport_retried = True
                    time.sleep(0.25)
                    continue
                return None, "network"
        return None, "other"

    def test_connection(self) -> tuple[bool, str]:
        """Cheap round-trip used by the UI's "Test Gemini" button."""
        if not self.online:
            return False, (
                "No GEMINI_API_KEY found (or the google-genai package is "
                "missing). Gemini features run in offline mode."
            )
        try:
            self._generate_json(
                'Reply with the JSON object {"ok": true}.',
                {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            )
        except (GeminiError, RuntimeError, ValueError) as error:
            return False, str(error)
        return True, f"Connected using model {self.last_model_used}."

    # -------------------------------------------------------------- features
    def extract_interventions(
        self,
        request: str,
        available_columns: list[str],
        baseline_values: dict[str, float] | None = None,
        column_stats: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, float]:
        """Turn a natural-language what-if into validated intervention values."""
        if not self.online:
            raise RuntimeError(_OFFLINE_MESSAGE)
        if not available_columns:
            raise ValueError("At least one numeric column is required.")
        if not isinstance(request, str) or not request.strip():
            raise ValueError("Describe the change you want to test.")
        if column_stats:
            available = {
                column: column_stats[column]
                for column in available_columns
                if column in column_stats
            }
        elif baseline_values is not None:
            available = {
                column: baseline_values[column]
                for column in available_columns
                if column in baseline_values
            }
        else:
            available = available_columns
        parsed = self._generate_json(
            INTERVENTION_PROMPT.format(columns=available, request=request.strip()),
            {
                "type": "object",
                "properties": {
                    "interventions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "variable": {
                                    "type": "string",
                                    "enum": available_columns,
                                },
                                "value": {"type": "number"},
                                "change_percent": {"type": "number"},
                            },
                            "required": ["variable"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["interventions"],
                "additionalProperties": False,
            },
        )
        try:
            interventions = parsed.get("interventions")
            if isinstance(interventions, list):
                converted = {}
                for item in interventions:
                    if not isinstance(item, dict):
                        raise ValueError("Each intervention must be a JSON object.")
                    variable = item.get("variable")
                    values = {k: v for k, v in item.items() if k != "variable"}
                    if not isinstance(variable, str) or variable in converted:
                        raise ValueError(
                            "Gemini returned an invalid intervention list."
                        )
                    if len(values) != 1:
                        raise ValueError(
                            f"Intervention for {variable} must contain one value."
                        )
                    converted[variable] = values
                parsed["interventions"] = converted
            return validate_interventions(parsed, available_columns, baseline_values)
        except ValueError as error:
            self._reject(error)

    def suggest_graph(
        self,
        columns: dict[str, dict[str, float]],
        outcome: str,
        business_context: str = "",
    ) -> list[dict[str, str]]:
        """Propose DAG edges as ``[{"cause", "effect", "reason"}]``.

        The caller must still validate acyclicity (``graph_from_edges``) and
        let the user review the result: these are hypotheses, not discoveries.
        """
        if not self.online:
            raise RuntimeError(_OFFLINE_MESSAGE)
        names = list(columns)
        if outcome not in names or len(names) < 2:
            raise ValueError("Need an outcome and at least one other variable.")
        parsed = self._generate_json(
            graph_prompt(columns, outcome, business_context.strip()),
            {
                "type": "object",
                "properties": {
                    "edges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "cause": {"type": "string", "enum": names},
                                "effect": {"type": "string", "enum": names},
                                "reason": {"type": "string"},
                            },
                            "required": ["cause", "effect", "reason"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["edges"],
                "additionalProperties": False,
            },
        )
        edges, seen = [], set()
        for item in parsed.get("edges", []):
            if not isinstance(item, dict):
                continue
            cause, effect = item.get("cause"), item.get("effect")
            if (
                cause not in names
                or effect not in names
                or cause == effect
                or cause == outcome
                or (cause, effect) in seen
            ):
                continue
            seen.add((cause, effect))
            reason = item.get("reason")
            edges.append(
                {
                    "cause": cause,
                    "effect": effect,
                    "reason": reason.strip() if isinstance(reason, str) else "",
                }
            )
        if not edges:
            self._reject(ValueError("Gemini did not propose any usable causal edges."))
        return edges

    def _grounded_text(self, prompt: str, schema: dict, field: str, context: str):
        """Generate text for ``field``; return (text, ungrounded_numbers)."""
        parsed = self._generate_json(prompt, schema)
        text = parsed.get(field)
        if not isinstance(text, str) or not text.strip():
            self._reject(ValueError(f"Gemini returned no {field}."))
        bad = ungrounded_numbers(text, context)
        if bad:
            _cache.pop(self._last_cache_key, None)
        return text.strip(), bad

    def explain(self, context: str, question: str | None = None) -> str:
        """Explain results (or answer a question about them) in plain language.

        Numbers in the answer must exist in the calculated context. If Gemini
        cites other numbers, or is unavailable, a deterministic summary built
        from the calculated values is returned instead.
        """
        if not self.online:
            return (
                "Offline mode (Gemini not configured). Calculated summary:\n\n"
                + template_explanation(context)
            )
        safe = _safe_context(context)
        schema = {
            "type": "object",
            "properties": {"explanation": {"type": "string"}},
            "required": ["explanation"],
            "additionalProperties": False,
        }
        prompt = explanation_prompt(safe, question)
        text, bad = self._grounded_text(prompt, schema, "explanation", safe)
        if bad:
            retry = (
                prompt
                + "\n\nYour previous answer used numbers that are not in the "
                f"context ({', '.join(bad[:5])}). Rewrite it using only numbers "
                "from the context, or none."
            )
            text, bad = self._grounded_text(retry, schema, "explanation", safe)
        if bad:
            return (
                "Gemini's wording cited numbers outside the calculated results, "
                "so a calculated summary is shown instead:\n\n"
                + template_explanation(safe)
            )
        return text

    def recommend(
        self,
        context: str,
        scenario_names: list[str],
        priority: str = "Maximize outcome",
    ) -> tuple[str, str]:
        if not scenario_names:
            raise ValueError("At least one calculated scenario is required.")
        safe = _safe_context(context)
        parsed = self._generate_json(
            recommendation_prompt(safe, scenario_names, priority),
            {
                "type": "object",
                "properties": {
                    "recommended_scenario": {
                        "type": "string",
                        "enum": scenario_names,
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["recommended_scenario", "rationale"],
                "additionalProperties": False,
            },
        )
        name = parsed.get("recommended_scenario")
        rationale = parsed.get("rationale")
        if name not in scenario_names:
            self._reject(
                ValueError("Gemini returned a scenario that was not calculated.")
            )
        if not isinstance(rationale, str) or not rationale.strip():
            self._reject(ValueError("Gemini returned no recommendation rationale."))
        bad = ungrounded_numbers(rationale, safe)
        if bad:
            self._reject(
                ValueError(
                    "Gemini's rationale cited numbers that are not in the "
                    f"calculated results ({', '.join(bad[:5])}); it was not "
                    "displayed."
                )
            )
        return name, rationale.strip()
