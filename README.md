# Track 1: The Inventory Desk (Mistral x ClickHouse hackathon)

Forecast 28 days of M5 sales per item and store, decide what to reorder with Mistral agents,
store everything in ClickHouse. Task list and team rules: [`docs/track1_tasks_4devs.pdf`](docs/track1_tasks_4devs.pdf).

## What is where

```
track1_data/        Dev 1  ClickHouse: tables, loading, data checks, submission export
track1_forecast/    Dev 2  Forecast evaluation: seasonal-naive baseline, WRMSSE, holdout scores
track1_agents/      Dev 3  Reorder agents: tools, decision rule, Critic, pipeline, batch run
tests/              all    Offline tests (no network, no ClickHouse, no Mistral key)
docs/                      Task list for the four devs
data/m5/            local  M5 CSV files, never committed (unzip m5.zip here)
```

| Folder | Main files |
|---|---|
| `track1_data/` | `schema.sql` (all `m5.*` tables), `load_data.py`, `checks.py` and its report `CLEANING.md`, `export_submission.py`, `ch.py` (shared ClickHouse client and `.env` loading) |
| `track1_forecast/` | `baseline.py` (MAE / RMSE proxy), `wrmsse.py` (official WRMSSE), `naive7d_*.json` (baseline holdout scores), `README.md` |
| `track1_agents/` | `pipeline.py` (the four agents: data, forecast, critic, drafter), `tools.py` (the contract tools and `compute_order`), `rules.py` (decision rule and assumed stock), `critic.py`, `llm.py` (Mistral call), `batch.py` |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                          # fill in the keys
mkdir -p data/m5 && unzip m5.zip -d data/m5   # M5 CSV files (or set M5_DATA_DIR)
```

## Run (from the repo root)

```bash
# Offline tests
python -m unittest discover -s tests -t .

# Dev 1: ClickHouse data
python -m track1_data.ch                 # test the connection
python -m track1_data.load_data          # create tables, load the CSVs
python -m track1_data.checks             # data checks -> track1_data/CLEANING.md
python -m track1_data.export_submission --model timestral-209M

# Dev 2: forecast evaluation
python -m track1_forecast.baseline       # MAE / RMSE proxy
python -m track1_forecast.wrmsse         # official WRMSSE

# Dev 3: reorder agents (TRACK1_SOURCE=clickhouse for live data, mock otherwise)
python -m track1_agents.batch --couples HOBBIES_1_001:CA_1
```

## For Dev 4 (observability and demo)

- One agent run is `track1_agents.pipeline.executer(item_id, store_id, run_id)`. Each agent step
  and tool call goes through `_etape(...)` in `track1_agents/pipeline.py` and lands in
  `Decision.trace`: that is the place to add the Langfuse spans.
- The Mistral call is `rediger(...)` in `track1_agents/llm.py` (model, latency and cost go there).
- Scores to attach: backtest error from `tools.get_backtest_error`, the Critic verdict
  (`critic.critiquer`), the rule used (`Decision.rule`).
- Langfuse keys go in `.env` (see `.env.example`), never in the repo.
- Batch decisions are written to `track1_agents/output/decisions.jsonl` (not committed) until
  they go to `m5.decisions`.
