# The Inventory Desk (Mistral x ClickHouse hackathon)

Forecast 28 days of M5 sales per item and store, decide what to reorder with Mistral agents,
store everything in ClickHouse. Task list and team rules: [`docs/track1_tasks_4devs.pdf`](docs/track1_tasks_4devs.pdf).

## What is where

```
data/       Dev 1  ClickHouse: tables, loading, data checks, submission export
data/m5/    local  M5 CSV files, never committed (unzip m5.zip here)
forecast/   Dev 2  Forecast evaluation: seasonal-naive baseline, WRMSSE, holdout scores
agents/     Dev 3  Reorder agents: tools, decision rule, Critic, pipeline, batch run
tests/      all    Offline tests (no network, no ClickHouse, no Mistral key)
docs/              Task list for the four devs
```

| Folder | Main files |
|---|---|
| `data/` | `schema.sql` (all `m5.*` tables), `load_data.py`, `checks.py` and its report `CLEANING.md`, `export_submission.py`, `ch.py` (shared ClickHouse client and `.env` loading) |
| `forecast/` | `baseline.py` (MAE / RMSE proxy), `wrmsse.py` (official WRMSSE), `naive7d_*.json` (baseline holdout scores), `README.md` |
| `agents/` | `pipeline.py` (the four agents: data, forecast, critic, drafter), `tools.py` (the contract tools and `compute_order`), `rules.py` (decision rule and assumed stock), `critic.py`, `llm.py` (Mistral call), `batch.py` |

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
python -m data.ch                 # test the connection
python -m data.load_data          # create tables, load the CSVs
python -m data.checks             # data checks -> data/CLEANING.md
python -m data.export_submission --model timestral-209M

# Dev 2: forecast evaluation
python -m forecast.baseline       # MAE / RMSE proxy
python -m forecast.wrmsse         # official WRMSSE

# Dev 3: reorder agents (TRACK1_SOURCE=clickhouse for live data, mock otherwise)
python -m agents.batch --couples HOBBIES_1_001:CA_1
```

## For Dev 4 (observability and demo)

- One agent run is `agents.pipeline.executer(item_id, store_id, run_id)`. Each agent step
  and tool call goes through `_etape(...)` in `agents/pipeline.py` and lands in
  `Decision.trace`: that is the place to add the Langfuse spans.
- The Mistral call is `rediger(...)` in `agents/llm.py` (model, latency and cost go there).
- Scores to attach: backtest error from `tools.get_backtest_error`, the Critic verdict
  (`critic.critiquer`), the rule used (`Decision.rule`).
- Langfuse keys go in `.env` (see `.env.example`), never in the repo.
- Batch decisions are written to `agents/output/decisions.jsonl` (not committed) until
  they go to `m5.decisions`.
