import streamlit as st

from src.ai.gemini_service import GeminiService
from src.utils.constants import DATASET_NAME_KEY, GRAPH_KEY, SCENARIO_RESULTS_KEY, SELECTED_OUTCOME_KEY
from src.utils.session import init_state, safe_page_link

st.set_page_config(page_title="CausaLite", page_icon="🔀", layout="wide")
init_state()

st.title("CausaLite")
st.subheader("Ask “what if?” of your own business data")
st.write(
    "Upload a table, state your causal assumptions as a graph (Gemini can draft it), "
    "simulate interventions such as “raise ad spend 20%”, and get uncertainty "
    "intervals, validation checks and a plain-language explanation."
)

service = GeminiService()
col1, col2, col3 = st.columns(3)
col1.metric("Dataset", st.session_state[DATASET_NAME_KEY] or "None loaded")
col2.metric("Outcome", st.session_state[SELECTED_OUTCOME_KEY] or "Not set")
col3.metric("Scenarios run", len(st.session_state[SCENARIO_RESULTS_KEY]))

st.markdown(
    "1. **Data** — upload a CSV/XLSX or load a sample\n"
    "2. **Causal Graph** — declare (or let Gemini propose) what causes what\n"
    "3. **What-If** — describe a change in words or numbers, then run and validate it\n"
    "4. **Compare & Ask Gemini** — compare scenarios, get an explanation or recommendation"
)
safe_page_link("pages/1_Data.py", "Start with your data →")

st.sidebar.subheader("Gemini")
if service.online:
    st.sidebar.caption(f"Key found. Model order: {', '.join(service.models)}")
    if st.sidebar.button("Test connection"):
        with st.spinner("Contacting Gemini…"):
            ok, message = service.test_connection()
        (st.sidebar.success if ok else st.sidebar.error)(message)
else:
    st.sidebar.warning(
        "Offline: add GEMINI_API_KEY to .env or .streamlit/secrets.toml. "
        "Everything except the Gemini features still works."
    )
