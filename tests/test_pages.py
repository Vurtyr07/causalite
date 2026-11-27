from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.ai.gemini_service as gs
from src.data.loader import load_sample_csv
from src.data.preprocessing import clean_dataset
from src.utils.constants import DATA_KEY, DATASET_NAME_KEY, SCENARIO_RESULTS_KEY

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 120


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    gs._cache.clear()
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_MODEL_FALLBACKS"):
        monkeypatch.delenv(name, raising=False)


def _page(name):
    at = AppTest.from_file(str(ROOT / name), default_timeout=TIMEOUT)
    at.session_state[DATA_KEY] = clean_dataset(load_sample_csv("synthetic_business.csv"))[0]
    at.session_state[DATASET_NAME_KEY] = "synthetic_business.csv"
    return at


def test_home_page_runs_offline():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception


def test_data_page_loads_a_sample():
    at = AppTest.from_file(str(ROOT / "pages/1_Data.py"), default_timeout=TIMEOUT).run()
    assert not at.exception
    load = [b for b in at.button if b.label == "Load sample"][0]
    load.click().run()
    assert not at.exception
    assert at.session_state[DATA_KEY] is not None


def test_graph_page_renders_with_data():
    at = _page("pages/2_Causal_Graph.py").run()
    assert not at.exception
    assert [message.value for message in at.success] == [
        "Valid directed acyclic graph."
    ]
    assert len(at.get("plotly_chart")) == 1


def test_what_if_page_runs_a_scenario_and_checks():
    at = _page("pages/3_What_If.py").run()
    assert not at.exception
    run = [b for b in at.button if b.label == "Run what-if"][0]
    run.click().run()
    assert not at.exception
    assert len(at.session_state[SCENARIO_RESULTS_KEY]) == 1
    quick = [b for b in at.button if b.label.startswith("Run Conservative")][0]
    quick.click().run()
    assert not at.exception
    assert len(at.session_state[SCENARIO_RESULTS_KEY]) >= 3


def test_compare_page_gives_offline_summary():
    at = _page("pages/3_What_If.py").run()
    [b for b in at.button if b.label == "Run what-if"][0].click().run()
    at2 = AppTest.from_file(str(ROOT / "pages/4_Compare_and_Ask_Gemini.py"), default_timeout=TIMEOUT)
    for key in (DATA_KEY, DATASET_NAME_KEY, SCENARIO_RESULTS_KEY):
        at2.session_state[key] = at.session_state[key]
    at2.session_state["graph"] = at.session_state["graph"]
    at2.session_state["selected_outcome"] = at.session_state["selected_outcome"]
    at2.run()
    assert not at2.exception
    [b for b in at2.button if b.label == "Explain"][0].click().run()
    assert not at2.exception
    assert any("Offline mode" in m.value for m in at2.markdown)


def _fake_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def fake(self, prompt, schema):
        props = schema["properties"]
        if "interventions" in props:
            return {"interventions": [{"variable": "TV", "change_percent": 25}]}
        if "edges" in props:
            return {"edges": [
                {"cause": "Seasonality", "effect": "TV", "reason": "budgets follow season"},
                {"cause": "TV", "effect": "Sales", "reason": "ads drive demand"},
            ]}
        if "recommended_scenario" in props:
            return {"recommended_scenario": schema["properties"]["recommended_scenario"]["enum"][0],
                    "rationale": "Largest assumption-dependent gain."}
        return {"explanation": "Results are assumption-dependent."}

    monkeypatch.setattr(gs.GeminiService, "_generate_json", fake)


def test_gemini_translates_words_into_what_if_inputs(monkeypatch):
    _fake_gemini(monkeypatch)
    at = _page("pages/3_What_If.py").run()
    at.text_input(key="wi_request").set_value("raise TV by 25%").run()
    [b for b in at.button if b.label == "Translate"][0].click().run()
    assert not at.exception
    assert at.session_state["wi_vars"] == ["TV"]
    assert at.session_state["wi_mode_TV"] == "Exact value"
    mean_tv = at.session_state[DATA_KEY]["TV"].mean()
    assert at.session_state["wi_exact_TV"] == pytest.approx(mean_tv * 1.25)


def test_gemini_graph_proposal_can_replace_graph(monkeypatch):
    _fake_gemini(monkeypatch)
    at = _page("pages/2_Causal_Graph.py").run()
    [b for b in at.button if b.label == "Propose graph with Gemini"][0].click().run()
    assert not at.exception
    assert len(at.session_state["graph_proposal"]) == 2
    [b for b in at.button if b.label == "Replace my graph with these edges"][0].click().run()
    assert not at.exception
    assert set(at.session_state["graph"].edges) == {("Seasonality", "TV"), ("TV", "Sales")}


def test_compare_page_uses_gemini_for_explanation_and_recommendation(monkeypatch):
    _fake_gemini(monkeypatch)
    at = _page("pages/3_What_If.py").run()
    [b for b in at.button if b.label == "Run what-if"][0].click().run()
    at2 = AppTest.from_file(str(ROOT / "pages/4_Compare_and_Ask_Gemini.py"), default_timeout=TIMEOUT)
    for key in (DATA_KEY, DATASET_NAME_KEY, SCENARIO_RESULTS_KEY, "graph", "selected_outcome"):
        at2.session_state[key] = at.session_state[key]
    at2.run()
    [b for b in at2.button if b.label == "Explain"][0].click().run()
    assert not at2.exception
    assert any("assumption-dependent" in m.value for m in at2.markdown)
    [b for b in at2.button if b.label == "Get Gemini's recommendation"][0].click().run()
    assert not at2.exception
    assert any("Gemini recommends" in m.value for m in at2.markdown)
