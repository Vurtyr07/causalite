# --- Gemini -----------------------------------------------------------------
# Free-tier-friendly default. Override with GEMINI_MODEL; comma-separated
# fallbacks in GEMINI_MODEL_FALLBACKS are tried if a model is missing/retired.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_FALLBACKS = ("gemini-3.5-flash", "gemini-3.1-flash-lite")
GEMINI_REQUEST_TIMEOUT_MS = 30_000
GEMINI_TRANSIENT_HTTP_STATUSES = frozenset({408, 500, 502, 503, 504})
GEMINI_MAX_RATE_LIMIT_WAIT_SECONDS = 45  # longer waits mean the daily cap is hit
GEMINI_CACHE_SIZE = 64

# --- Data / modelling limits --------------------------------------------------
DEFAULT_RANDOM_SEED = 42
MIN_CAUSAL_ROWS = 30
MIN_MONTE_CARLO_SAMPLES = 100
DEFAULT_MONTE_CARLO_SAMPLES = 1000
MIN_BOOTSTRAP_COUNT = 2
DEFAULT_BOOTSTRAP_COUNT = 200
BOOTSTRAP_COUNT_OPTIONS = (100, DEFAULT_BOOTSTRAP_COUNT, 500)
EXTRAPOLATION_PERCENTILES = (5.0, 95.0)

DEFAULT_CONFIDENCE_LEVEL = 95
CONFIDENCE_INTERVAL_PERCENTILES = {
    80: (10.0, 90.0),
    90: (5.0, 95.0),
    95: (2.5, 97.5),
}

SCENARIO_INTERVENTION_PERCENTAGES = {
    "Conservative": 10,
    "Moderate": 20,
    "Aggressive": 30,
}
CUSTOM_INTERVENTION_PERCENT_RANGE = (-50, 150)
DEFAULT_CUSTOM_INTERVENTION_PERCENT = 20

# --- Refutation ---------------------------------------------------------------
PLACEBO_PERMUTATIONS = 200
PLACEBO_P_VALUE_THRESHOLD = 0.05
RANDOM_COMMON_CAUSE_P95_SE_THRESHOLD = 2.0
REFUTATION_RANDOM_CAUSE_PERCENTILE = 95
DATA_SUBSET_MIN_CI_COVERAGE = 0.80
REFUTATION_ITERATIONS = 100
DATA_SUBSET_FRACTION = 0.80

# --- Sensitivity --------------------------------------------------------------
DEFAULT_SENSITIVITY_PCT = 10
MIN_SENSITIVITY_PCT = 1
MAX_SENSITIVITY_PCT = 100
GRAPH_ROBUSTNESS_RELATIVE_CHANGE_THRESHOLD = 0.10

# --- Streamlit session keys ---------------------------------------------------
DATA_KEY = "data"
DATASET_NAME_KEY = "dataset_name"
INCLUDE_IDENTIFIER_COLUMNS_KEY = "include_identifier_columns"
SELECTED_OUTCOME_KEY = "selected_outcome"
GRAPH_KEY = "graph"
SCENARIO_RESULTS_KEY = "scenario_results"
CONFIDENCE_LEVEL_KEY = "simulation_confidence_level"
LOG_TRANSFORM_KEY = "log_transform_variables"
REFUTATION_REPORTS_KEY = "refutation_reports"
AI_EXPLANATION_KEY = "ai_explanation"
