# The Inventory Desk (Mistral x ClickHouse hackathon)

Forecast 28 days of M5 sales per item and store, decide what to reorder with Mistral agents,
store everything in ClickHouse. Task list: `track1_tasks_4devs.pdf`.

## Layout

| Folder | Owner | What |
|---|---|---|
| `track3/data/` | Dev 1 | ClickHouse schema, loading, data checks (`CLEANING.md`), submission export |
| `track3/forecast/` | Dev 2 | Seasonal-naive baseline, official WRMSSE, holdout scores (`*.json`) |
| `track3/agents/` | Dev 3 | Tools, decision rule, Critic, pipeline, batch run |
| `track3/tests/` | all | Offline tests (no network, no ClickHouse) |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # fill in the keys
mkdir -p data/m5 && unzip m5.zip -d data/m5   # M5 CSV files (or set M5_DATA_DIR)
```

## Run (from the repo root)

```bash
python -m unittest discover -s track3/tests -t .          # offline tests
python -m track3.data.ch                                  # test the ClickHouse connection
python -m track3.data.load_data && python -m track3.data.checks
python -m track3.forecast.baseline                        # MAE / RMSE proxy
python -m track3.forecast.wrmsse                          # official WRMSSE
python -m track3.agents.batch --couples HOBBIES_1_001:CA_1   # TRACK1_SOURCE=clickhouse for live data
python -m track3.data.export_submission --model timestral-209M
```
