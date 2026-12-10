# GrowthLens

AI-assisted growth analytics and experimentation for a synthetic wealth-tech product. Core metrics are computed deterministically with Python; an optional LLM interprets aggregate results.

> **Data notice:** The included dataset is synthetic. Results are for engineering demonstrations only and must not be represented as real company or customer outcomes.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py` instead of `python`.

## Test

```bash
python -m pytest -q
```

## Optional OpenAI integration

Create an API key at https://platform.openai.com/api-keys, configure API billing separately, and set `OPENAI_API_KEY` in your process environment. Optionally set `LLM_MODEL` (default: `gpt-4o-mini`). Never commit API keys, local databases, uploaded customer files, or `.env` files.

PowerShell example:

```powershell
$secret = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
py -m streamlit run app.py
```

## Project layout

- `engine.py`: reproducible synthetic data generation, funnel, retention, experiment statistics and summary insights.
- `storage.py`: validation and SQLite persistence.
- `advanced.py`: sample-size planning, outcome comparisons, rule-based recommendations, anomaly diagnostics and exploratory churn modelling.
- `ai.py`: optional LLM interpretation of aggregate metrics.
- `app.py`: Streamlit interface, visualisations, data import and report download.
- `tests/`: deterministic unit and integration tests.

## Current known limitations

- Churn model is exploratory and currently has no demonstrated predictive value on the baseline synthetic data. The generator's retention activity is largely independent of early engagement.
- Retention reports exact-day D1/D7/D30 activity, not rolling retention.
- Three outcome rows compare different funnel milestones within one simulated randomized assignment; they are not three independent campaigns.
- Recommendation ICE confidence/ease values are heuristic placeholders and require calibration.
- Anomaly flags are exploratory and need alert validation before operational use.
- API and browser integration require local credentials and an environment capable of installing dependencies.
- Docker configuration is provided but should be built and tested in CI before relying on it in deployment.

## Reproducibility notes

The generator uses seed 42 by default. It creates 25,000 synthetic users and behavioural events. Treatment assignment deliberately changes a KYC-stage transition probability; measured lift is therefore a planted synthetic effect, not evidence of real-world impact.

## CSV import schema

Users CSV: `user_id,signup,channel,group,stage,converted`

Events CSV: `user_id,event,date`

Dates should be ISO-formatted. `converted` is 0/1 and `stage` ranges from 0 to 5. Import replaces the local active dataset. Use synthetic or appropriately anonymized data only.
