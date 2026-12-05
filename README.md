# The Inventory Desk (Mistral x ClickHouse hackathon)

Forecast 28 days of M5 sales per item and store, decide what to reorder with Mistral agents,
store everything in ClickHouse. Task list: `track1_tasks_4devs.pdf`.

## Layout

| Folder | Owner | What |
|---|---|---|
| `inventory_desk/clickhouse_data/` | Dev 1 | ClickHouse schema, loading, data checks (`CLEANING.md`), submission export |
| `inventory_desk/forecast_evaluation/` | Dev 2 | Seasonal-naive baseline, official WRMSSE, holdout scores (`*.json`) |
| `inventory_desk/reorder_agents/` | Dev 3 | Tools, decision rule, Critic, pipeline, batch run |
| `inventory_desk/tests/` | all | Offline tests (no network, no ClickHouse) |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # fill in the keys
mkdir -p data/m5 && unzip m5.zip -d data/m5   # M5 CSV files (or set M5_DATA_DIR)
```

## Run (from the repo root)

```bash
# Offline tests (no network, no ClickHouse)
python -m unittest discover -s inventory_desk/tests -t .

# Dev 1: ClickHouse data
python -m inventory_desk.clickhouse_data.ch                 # test the connection
python -m inventory_desk.clickhouse_data.load_data          # create tables, load the CSVs
python -m inventory_desk.clickhouse_data.checks             # data checks -> CLEANING.md
python -m inventory_desk.clickhouse_data.export_submission --model timestral-209M

# Dev 2: forecast evaluation
python -m inventory_desk.forecast_evaluation.baseline       # MAE / RMSE proxy
python -m inventory_desk.forecast_evaluation.wrmsse         # official WRMSSE

# Dev 3: reorder agents (TRACK1_SOURCE=clickhouse for live data)
python -m inventory_desk.reorder_agents.batch --couples HOBBIES_1_001:CA_1
```
