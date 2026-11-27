# CausaLite

Ask "what if?" of your own tabular business data. CausaLite fits a causal model
under a graph **you** declare (Gemini can draft it), simulates interventions
("raise TV spend 25%", "set price to 9.5"), and reports uncertainty, validation
checks and a plain-language explanation.

## Run it

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Edit `.env` and set `GEMINI_API_KEY` to your own key from
https://aistudio.google.com/apikey. Press **Test connection** in the sidebar.
Without a key everything still works except the Gemini features, which fall
back to a calculated summary.

## Workflow

1. **Data**: upload CSV/XLSX (up to 20 MB) or load a sample. ID-like columns are excluded automatically.
2. **Causal Graph**: pick the outcome, then edit arrows manually or ask Gemini to propose them from column names and summary statistics. Review each arrow; the answers are only as good as this graph.
3. **What-If**: describe the change in words (Gemini converts it to numbers) or set values manually. Optional log-scale for diminishing returns. Results show baseline vs scenario, a bootstrap interval for the effect, and an extrapolation check against the observed data range.
   - Checks: graph robustness, sensitivity, refutation tests (placebo, random common cause, data subset) and a DoWhy backdoor cross-check.
4. **Compare & Ask Gemini**: compare scenarios, get a rule-based pick, ask Gemini to explain results, answer a question, or recommend a scenario.

## How the causal part works

A linear structural model is fitted to the data under your DAG. An intervention
sets a variable to a value (cutting its incoming arrows) and the change
propagates to the outcome through the fitted equations. Intervals come from
bootstrap refits plus residual noise. This is **assumption-based** inference: it
is valid only if the graph is right and there is no unmeasured confounding.

## How Gemini is used (and constrained)

- Receives only column names, mean/min/max, and calculated scenario results. Never your rows.
- Structured JSON output with enums limited to your column names.
- Explanations may quote numbers only if they appear in the calculated results; otherwise a calculated summary is shown instead.
- Model fallback (`GEMINI_MODEL`, `GEMINI_MODEL_FALLBACKS`), automatic wait on per-minute rate limits, response caching to save free-tier quota, and specific error messages (bad key, missing model, quota).

## Tests

```bash
python -m pytest
```

`tests/synthetic.py` generates data with known coefficients so the tests can
check that the estimator recovers true effects.
