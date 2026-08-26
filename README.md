# Cook What You Have

Pantry-first recipe recommender. Enter the ingredients you actually have;
get recipes you can cook now, each with a reason for why it was chosen.

Full documentation is in progress. See `docs/` once complete.

## Quick start (backend)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt

# build model artifacts from the raw CSVs
python -m app.data_prep data/raw data/processed

# run the API
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the interactive API explorer.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | corpus stats and readiness |
| GET | `/api/ingredients?q=tom` | ingredient autocomplete |
| POST | `/api/recommend` | recommendations with explanations |
