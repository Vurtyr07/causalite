import json
from types import SimpleNamespace

import pytest
from google.genai.errors import APIError

import src.ai.gemini_service as gs
from src.ai.gemini_service import GeminiError, GeminiService, build_context
from src.ai.grounding import ungrounded_numbers
from src.ai.response_parser import validate_interventions
from src.utils.constants import DEFAULT_GEMINI_MODEL, GEMINI_REQUEST_TIMEOUT_MS


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    gs._cache.clear()
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_MODEL_FALLBACKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gs.time, "sleep", lambda _: None)
    yield
    gs._cache.clear()


def _install_fake_client(monkeypatch, generate_content, expected_api_key="test-key"):
    clients = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            return generate_content(model, contents, config)

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            assert api_key == expected_api_key
            self.http_options = http_options
            self.models = FakeModels()
            self.closed = False
            clients.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(gs, "genai", SimpleNamespace(Client=FakeClient))
    return clients


def _ok(payload):
    return SimpleNamespace(text=json.dumps(payload))


def _context():
    return build_context(
        dataset_columns=["TV", "Sales"],
        baseline_values={"TV": 100.0, "Sales": 500.0},
        calculated_scenarios=[
            {
                "scenario": "Moderate",
                "outcome": "Sales",
                "baseline_outcome": 500.0,
                "intervention_outcome": 520.5,
                "absolute_change": 20.5,
                "percentage_change": 4.1,
                "lower_interval": 10.0,
                "upper_interval": 31.0,
                "interventions": {"TV": 120.0},
            }
        ],
        graph_edges=[("TV", "Sales")],
        assumptions=["Linear model"],
        outcome="Sales",
        confidence_level=95,
    )


# ----------------------------------------------------------------- requests
def test_request_uses_timeout_schema_and_validates_interventions(monkeypatch):
    seen = {}

    def generate_content(model, contents, config):
        seen.update(model=model, contents=contents, config=config)
        return _ok({"interventions": [{"variable": "TV", "change_percent": 20}]})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    clients = _install_fake_client(monkeypatch, generate_content)
    service = GeminiService()

    assert service.extract_interventions(
        "increase TV", ["TV"], {"TV": 100.0}
    ) == {"TV": 120.0}
    assert seen["model"] == "test-model"
    assert "increase TV" in seen["contents"]
    assert "test-key" not in seen["contents"]
    assert seen["config"].response_mime_type == "application/json"
    assert seen["config"].response_json_schema["type"] == "object"
    assert clients[0].http_options.timeout == GEMINI_REQUEST_TIMEOUT_MS
    assert clients[0].closed
    assert service.last_model_used == "test-model"


def test_default_model_is_not_a_placeholder(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert GeminiService().model == DEFAULT_GEMINI_MODEL
    assert "hydrogen" not in DEFAULT_GEMINI_MODEL


def test_secrets_are_read_before_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    monkeypatch.setattr(
        gs,
        "_streamlit_secret",
        lambda name: {"GEMINI_API_KEY": "secret-key", "GEMINI_MODEL": "secret-model"}.get(
            name
        ),
    )
    service = GeminiService()
    assert (service.api_key, service.model) == ("secret-key", "secret-model")


def test_offline_behaviour():
    service = GeminiService()
    assert not service.online
    with pytest.raises(RuntimeError, match="unavailable"):
        service.extract_interventions("x", ["TV"])
    text = service.explain(_context())
    assert text.startswith("Offline mode")
    assert "520.50" in text  # deterministic summary uses calculated values
    ok, message = service.test_connection()
    assert not ok and "GEMINI_API_KEY" in message


# ------------------------------------------------------- failure handling
def test_missing_model_falls_back_to_next_model(monkeypatch):
    tried = []

    def generate_content(model, contents, config):
        tried.append(model)
        if model == "retired-model":
            raise APIError(404, {"error": {"message": "models/retired-model is not found", "status": "NOT_FOUND"}})
        return _ok({"explanation": "Sales rise."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "retired-model")
    monkeypatch.setenv("GEMINI_MODEL_FALLBACKS", "backup-model")
    _install_fake_client(monkeypatch, generate_content)
    service = GeminiService()
    assert service.explain(_context()) == "Sales rise."
    assert tried == ["retired-model", "backup-model"]
    assert service.last_model_used == "backup-model"


def test_per_minute_rate_limit_waits_then_retries(monkeypatch):
    calls, sleeps = [], []

    def generate_content(model, contents, config):
        calls.append(1)
        if len(calls) == 1:
            raise APIError(
                429,
                {
                    "error": {
                        "message": "quota",
                        "status": "RESOURCE_EXHAUSTED",
                        "details": [{"retryDelay": "20s"}],
                    }
                },
            )
        return _ok({"explanation": "Sales rise."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gs.time, "sleep", sleeps.append)
    _install_fake_client(monkeypatch, generate_content)
    assert GeminiService().explain(_context()) == "Sales rise."
    assert len(calls) == 2
    assert any(abs(value - 20.5) < 1e-6 for value in sleeps)


def test_daily_quota_moves_on_and_finally_reports_quota(monkeypatch):
    tried = []

    def generate_content(model, contents, config):
        tried.append(model)
        raise APIError(
            429,
            {
                "error": {
                    "message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "a")
    monkeypatch.setenv("GEMINI_MODEL_FALLBACKS", "b")
    _install_fake_client(monkeypatch, generate_content)
    with pytest.raises(GeminiError) as error:
        GeminiService().explain(_context())
    assert error.value.kind == "quota"
    assert tried == ["a", "b"]


def test_transient_errors_retry_once(monkeypatch):
    attempts = []

    def generate_content(model, contents, config):
        attempts.append(1)
        if len(attempts) == 1:
            raise APIError(503, {"message": "temporarily unavailable"})
        return _ok({"explanation": "Results are comparable."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    clients = _install_fake_client(monkeypatch, generate_content)
    assert GeminiService().explain(_context()) == "Results are comparable."
    assert len(attempts) == 2 and clients[0].closed


def test_timeout_retries_once_then_reports_network(monkeypatch):
    attempts = []

    def generate_content(model, contents, config):
        attempts.append(1)
        raise TimeoutError("slow")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(monkeypatch, generate_content)
    with pytest.raises(GeminiError) as error:
        GeminiService().explain(_context())
    assert error.value.kind == "network" and len(attempts) == 2


def test_auth_failure_is_specific_not_retried_and_hides_key(monkeypatch):
    attempts = []
    api_key = "private-test-api-key"

    def generate_content(model, contents, config):
        attempts.append(1)
        raise APIError(400, {"error": {"message": f"API key not valid {api_key}", "status": "INVALID_ARGUMENT"}})

    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    _install_fake_client(monkeypatch, generate_content, expected_api_key=api_key)
    with pytest.raises(GeminiError) as error:
        GeminiService().explain(_context())
    assert error.value.kind == "auth"
    assert len(attempts) == 1
    assert api_key not in str(error.value)


def test_identical_requests_are_cached(monkeypatch):
    calls = []

    def generate_content(model, contents, config):
        calls.append(1)
        return _ok({"explanation": "Sales rise."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(monkeypatch, generate_content)
    service = GeminiService()
    service.explain(_context())
    service.explain(_context())
    assert len(calls) == 1


def test_test_connection_reports_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "m1")
    _install_fake_client(monkeypatch, lambda *a: _ok({"ok": True}))
    assert GeminiService().test_connection() == (True, "Connected using model m1.")


# ------------------------------------------------------------ explanations
def test_explanation_may_quote_calculated_numbers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(
        monkeypatch,
        lambda *a: _ok({"explanation": "Moderate lifts Sales by 20.5 (4.1%), assumption-dependent."}),
    )
    assert "20.5" in GeminiService().explain(_context())


def test_invented_numbers_trigger_retry_then_calculated_fallback(monkeypatch):
    calls = []

    def generate_content(model, contents, config):
        calls.append(contents)
        return _ok({"explanation": "Sales will reach 999 next year."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(monkeypatch, generate_content)
    text = GeminiService().explain(_context())
    assert len(calls) == 2
    assert "999" in calls[1]  # the retry names the offending number
    assert "999" not in text
    assert "520.50" in text


def test_question_is_passed_to_prompt(monkeypatch):
    seen = {}

    def generate_content(model, contents, config):
        seen["contents"] = contents
        return _ok({"explanation": "It depends on the graph."})

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(monkeypatch, generate_content)
    GeminiService().explain(_context(), question="Why is the interval wide?")
    assert "Why is the interval wide?" in seen["contents"]


def test_context_and_request_exclude_raw_rows_and_api_keys(monkeypatch):
    api_key = "private-test-api-key"
    marker = "uploaded-row-must-not-be-sent"
    context = json.loads(_context())
    context["raw_uploaded_rows"] = [{"Customer": marker}]
    context["assumptions"] = [f"Do not disclose {api_key}"]
    captured = {}

    def generate_content(model, contents, config):
        captured["contents"] = contents
        return _ok({"explanation": "Declared assumptions apply."})

    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    _install_fake_client(monkeypatch, generate_content, expected_api_key=api_key)
    GeminiService().explain(json.dumps(context))
    assert marker not in captured["contents"]
    assert api_key not in captured["contents"]


# ---------------------------------------------------------- recommendation
def test_recommendation_is_limited_to_calculated_names(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured = {}

    def generate_content(model, contents, config):
        captured["config"] = config
        return _ok({"recommended_scenario": "Moderate", "rationale": "Largest gain, 20.5 units."})

    _install_fake_client(monkeypatch, generate_content)
    service = GeminiService()
    assert service.recommend(_context(), ["Moderate"], "Maximize outcome")[0] == "Moderate"
    schema = captured["config"].response_json_schema
    assert schema["properties"]["recommended_scenario"]["enum"] == ["Moderate"]


def test_recommendation_rejects_unknown_scenario_and_invented_numbers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    responses = iter(
        [
            {"recommended_scenario": "Invented", "rationale": "x"},
            {"recommended_scenario": "Moderate", "rationale": "Gains 777 units."},
        ]
    )
    _install_fake_client(monkeypatch, lambda *a: _ok(next(responses)))
    service = GeminiService()
    with pytest.raises(ValueError, match="not calculated"):
        service.recommend(_context(), ["Moderate"])
    with pytest.raises(ValueError, match="777"):
        service.recommend(_context(), ["Moderate"])


# ------------------------------------------------------------- graph ideas
def test_suggest_graph_filters_bad_edges(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    payload = {
        "edges": [
            {"cause": "Season", "effect": "TV", "reason": "Budgets follow season"},
            {"cause": "TV", "effect": "Sales", "reason": "Ads drive demand"},
            {"cause": "Sales", "effect": "TV", "reason": "outcome as cause"},
            {"cause": "TV", "effect": "TV", "reason": "self"},
            {"cause": "TV", "effect": "Sales", "reason": "duplicate"},
        ]
    }
    captured = {}

    def generate_content(model, contents, config):
        captured["schema"] = config.response_json_schema
        return _ok(payload)

    _install_fake_client(monkeypatch, generate_content)
    edges = GeminiService().suggest_graph(
        {"Season": {}, "TV": {}, "Sales": {}}, "Sales", "weekly retail data"
    )
    assert [(e["cause"], e["effect"]) for e in edges] == [("Season", "TV"), ("TV", "Sales")]
    assert captured["schema"]["properties"]["edges"]["items"]["properties"]["cause"]["enum"] == [
        "Season",
        "TV",
        "Sales",
    ]


def test_suggest_graph_requires_usable_edges(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    _install_fake_client(monkeypatch, lambda *a: _ok({"edges": []}))
    with pytest.raises(ValueError, match="usable"):
        GeminiService().suggest_graph({"TV": {}, "Sales": {}}, "Sales")


# ------------------------------------------------------- pure helper tests
def test_percent_intervention_uses_supplied_baseline():
    assert validate_interventions(
        {"interventions": {"TV": {"change_percent": -10}}}, ["TV"], {"TV": 200.0}
    ) == {"TV": 180.0}
    with pytest.raises(ValueError):
        validate_interventions(
            {"interventions": {"TV": {"change_percent": 10}}}, ["TV"], {"TV": 0.0}
        )


def test_intervention_values_reject_non_finite_numbers():
    for bad in (float("nan"), float("inf"), True, "12"):
        with pytest.raises(ValueError):
            validate_interventions({"interventions": {"TV": bad}}, ["TV"])
    with pytest.raises(ValueError, match="unknown"):
        validate_interventions({"interventions": {"Radio": 1.0}}, ["TV"])


def test_grounding_matches_rounded_numbers_only():
    context = _context()
    assert ungrounded_numbers("Sales rise by 20.5, about 4.1%.", context) == []
    assert ungrounded_numbers("Up 19 or so.", context) == ["19"]
    assert ungrounded_numbers("Reach 999.", context) == ["999"]
    assert ungrounded_numbers("A fall of -20.5 is not predicted.", context) == []
