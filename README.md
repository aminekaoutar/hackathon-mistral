# Ahead of Time, Track 1: the inventory desk

Forecast 28 days of daily demand for each of the 30,490 Walmart item-store series of M5 with
**Timestral**, then let agents draft a reorder for each item and store, with the uncertainty next
to it. A human approves every order. Data, forecasts, scores and decisions live in **ClickHouse**,
and every Mistral call is traced in **Langfuse**.

**Langfuse project:** _Dev 4: add the link here._

## How a question flows

```
"How much FOODS_3_090 should CA_1 order?"
  │
  ├─ Data agent ──────► get_sales, get_calendar, get_price        (ClickHouse, read-only user)
  ├─ Forecast agent ──► get_forecast, get_backtest_error          (Timestral by default)
  ├─ Critic ──────────► q10 <= median <= q90? error within limit? may send the plan back once
  └─ Drafter ─────────► compute_order (deterministic) + Mistral Large writes the reasoning
                          │
                          ▼
                 m5.decisions, approved = NULL ──► a human approves or rejects
```

- **The LLM never computes a quantity** (our rule B). `compute_order` applies a fixed rule
  (`agents/rules.py`): cover the q90 when the forecast revenue over the 28 days is $500 or
  more, the median otherwise.
- **There is no stock data in M5.** Every decision uses an assumed opening stock of two weeks of
  median demand, stored in `decisions.stock_assumed` and stated in the reasoning (rule C).
- **The agents' ClickHouse user** (`m5_agent`) cannot read the test window and cannot approve an
  order: ClickHouse refuses both, whatever the code does.
- The plan is fixed in code (`agents/pipeline.py`). Mistral Large writes the decision text
  from the computed numbers.

## Backtest: holdout d_1886 to d_1913 (28 days the models never saw), 30,490 series

| Model | MAE | RMSE | WRMSSE (official M5) | Context |
|---|---:|---:|---:|---|
| naive_7d (seasonal naive, baseline) | 1.232 | 2.759 | 0.975 | |
| naive_7d_events (baseline + event effects) | 1.237 | 2.750 | 0.842 | |
| timestral-5M | **0.933** | **2.163** | 4.729 | full history, zeros included |

**timestral-209M on the 10 highest-revenue series** (`forecast/forecast_clickhouse.py`): MAE from 2.8 to
20.2 units a day per series. 3 of the 10 series are under the Critic's MAE threshold (5).

MAE and RMSE are proxies over every series and day. WRMSSE is the official M5 metric
(`forecast/wrmsse.py`, 12 aggregation levels, `weights_validation.csv`).

**How to read it.** Timestral beats the baseline on MAE and RMSE but is much worse on WRMSSE.
Our hypothesis, not yet checked: the median under-forecasts slow-selling items, and that small
shortfall adds up across the 12 levels WRMSSE scores. For ordering, it means the median
under-orders, which is why high-revenue items use the q90.

All scores are in `m5.backtest`, one row per series plus one `ALL` row per run.

The test window (d_1914 to d_1941) is kept in its own table, `m5.sales_test`, and read only to score
the final forecast. The baseline's test-window WRMSSE of 6.49 is still being checked (its MAE
barely moves from the holdout), so we do not use it.

## The organizers' rules, and where each one is met

| Rule | Where |
|---|---|
| 1. Timestral makes every forecast | `m5.forecasts`, `model` = `timestral-*`. Timestral-209M forecasts the 10 highest-revenue series and Timestral-5M was backtested on all 30,490. The agents' `get_forecast` uses Timestral first (`TRACK1_MODEL`) and says when it falls back to the baseline. `submission.csv` is still the baseline (naive_7d_events), because Timestral does not cover every series yet |
| 2. Everything lands in ClickHouse | database `m5`: raw data, forecasts (with `created_at` and the model size in `model`), backtest, decisions, data checks. See `data/DATA.md` |
| 3. Everything shows up in Langfuse | `observability/` wraps every Mistral call: messages, tool calls, tokens, cost, latency |
| 4. One backtest | the table above, holdout d_1886 to d_1913 |
| 5. Nothing touches the real world unsupervised | `decisions.approved` stays NULL until a human approves (`data/approve.py`). The agent user cannot approve |
| 6. Tell us what's new | everything here was written during the event on 5 December 2026. _If anything was prepared beforehand, list it here._ |

## Repository

| Folder | Owner | What |
|---|---|---|
| `data/` | Dev 1 | ClickHouse schema, M5 loading, 10 data checks, submission export, approvals. Start with `DATA.md` |
| `forecast/` | Dev 2 | Timestral forecasts, seasonal-naive baseline, WRMSSE |
| `agents/` | Dev 3 | the agents, the tools, the decision rule, the Critic, the batch runner, the chat |
| `observability/` | Dev 4 | Langfuse tracing |
| `tests/` | all | offline tests: `python -m unittest discover -s tests -t .` |
| `docs/` | all | the task list for the four devs |

The M5 CSV files go in `data/m5/` (never committed; `M5_DATA_DIR` points elsewhere).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # then fill in the values shared privately

python data/ch.py                 # check the ClickHouse connection and list the tables
python data/load_data.py          # (Dev 1 only) load the M5 CSV files from data/
python data/checks.py             # data checks, written to m5.data_checks

python -m forecast.forecast_clickhouse --top 10 --write           # Timestral: backtest + forecast d_1914..d_1941

python -m agents.calcul_commandes --model timestral-209M        # orders from the stored forecasts, no LLM
TRACK1_SOURCE=clickhouse TRACK1_MODEL=timestral-209M python -m agents.batch --couples HOBBIES_1_354:CA_1

streamlit run agents/app.py         # chat with the agents in free text (browser)
python -m agents.chat               # the same chat in the terminal

python data/approve.py            # list the orders waiting for a human, then approve one
python data/export_submission.py --model naive_7d_events      # submission.csv
python -m observability.smoke_test         # one traced Mistral call
```

## Chat with the agents

`agents/orchestrator.py` lets a user ask in free text ("Should I reorder HOBBIES_1_001
at CA_1?", "why that rule?", "and at TX_2?"). Mistral Large (function calling, `MISTRAL_MODEL`)
plans the steps and calls the four agents as tools: `ask_data_agent`, `ask_forecast_agent`,
`run_critic`, `draft_decision`. Each answer shows the plan: which agent took each step, its input,
output and duration. Each chat turn is traced in Langfuse (`observability/`).

- The chat always reads live ClickHouse; the mock data in `agents/tools.py` only serves the
  offline tests. Forecasts are Timestral first, with the fallback models of `tools.get_forecast`.
- Rule B: the LLM never computes. Quantities come from `compute_order` through `draft_decision`,
  and the tools already return the totals and averages it quotes.
- Rule 5: no tool can approve. A drafted order lands in `m5.decisions` with `approved = NULL`
  (and in `agents/output/decisions.jsonl`). Only a human approves it: the button in the
  chat, `/approve RUN_ID` in the terminal chat, or `data/approve.py`.
- Without `MISTRAL_API_KEY` the chat runs offline: a simple router finds the item and store in
  the question and runs data, forecast, critic and drafter in that fixed order.

## Known limits

- The orders add up 28 daily quantiles. The sum of daily q90s overstates the q90 of the 28-day
  total, so the q90 rule over-orders a little.
- The opening stock is an assumption (two weeks of median demand), not data.
- An order covers 28 days, while stores restock every week.
- The Critic's MAE threshold is absolute, so it penalizes the big sellers.
- The Timestral WRMSSE gap above is explained by a hypothesis we have not yet tested.

## Local credentials

Copy `.env.example` to `.env` at the repository root and fill in the values from your team. Keep
`.env` local: it is ignored by Git and must never be committed or pasted into chat. The
`data/` scripts read `.env` on their own. To load it into a terminal session for the other
scripts:

```bash
set -a
source .env
set +a
```

The Timestral scripts load the Timestral weights locally and do not use `MISTRAL_API_KEY`.
