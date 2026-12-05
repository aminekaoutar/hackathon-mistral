# Track 1 data: the `m5` database

Owner: Dev 1. Every query below was run on our database before being written here.

## In 30 seconds

- Everything is in the **`m5` database on our ClickHouse Cloud**. In Python:
  `from data_pipeline.ch import get_client`, run from the repo root. Test your access with
  `python data_pipeline/ch.py`.
- **Train** on `sales_clean` (or slices of `sales_wide`). **Score the holdout** against `sales_daily`.
  **Score the final forecast** against `sales_test`, which no model or agent may read (rule A).
- **Write** forecasts to `forecasts`, scores to `backtest`, agent outputs to `decisions`.
- **Filter on `date`, never on `d`.** `d` is text: `d <= 'd_1885'` keeps 985 days instead of 1,885.
- Agent tools connect with `get_client(agent=True)`, everything else with `get_client()`.

## Time split

| Window | Days | Dates | Read from |
|---|---|---|---|
| Train | d_1 to d_1885 | 2011-01-29 to 2016-03-27 | `sales_clean`, `sales_wide` |
| Holdout (our backtest) | d_1886 to d_1913 | 2016-03-28 to 2016-04-24 | `sales_daily` |
| Forecast = test window | d_1914 to d_1941 | 2016-04-25 to 2016-05-22 | `sales_test`, **final score only** |

For the final forecast, train on d_1 to d_1913. Every series has at least 40 days of history
before d_1885, so no series launches inside the holdout.

## How the tables fit together

```
data/*.csv ──load_data.py──► sales_wide ──SQL unpivot──► sales_daily ──► sales_clean (view)
                                 └─────────────────────► series     (one row per item-store)
                             calendar   prices   weights   sales_test (kept apart, rule A)

Dev 2 ──► forecasts ──► backtest                 Dev 1 ──► data_checks
Dev 3 agents ──► decisions ◄── a human sets approved
```

## Who writes and who reads

| Table | Rows | Written by | Read by |
|---|---:|---|---|
| `sales_daily` | 58,327,370 | Dev 1 | Dev 2 (holdout score), agents |
| `sales_clean` (view) | 45,942,500 | (view) | Dev 2 (training), agents |
| `sales_wide` | 30,490 | Dev 1 | Dev 2 (Timestral batches) |
| `series` | 30,490 | Dev 1 | everyone, the export |
| `calendar` | 1,969 | Dev 1 | Dev 2 (covariates), agents |
| `prices` | 6,841,121 | Dev 1 | Dev 2 (covariates), agents |
| `weights` | 42,840 | Dev 1 | Dev 2 (WRMSSE), Dev 3 (revenue rule) |
| `sales_test` | 853,720 | Dev 1 | Dev 2, **final score only** |
| `forecasts` | | Dev 2 | agents (`get_forecast`), the export |
| `backtest` | | Dev 2 | agents (`get_backtest_error`), Dev 4 |
| `decisions` | | Dev 3's agents, then a human | Dev 4, the demo |
| `data_checks` | | Dev 1 | the judges |

The data tables are read-only for the team. Only Dev 1 reloads them, with `load_data.py`, which
never touches `forecasts`, `backtest`, `decisions` or `data_checks`.

## The tables

### Raw data

**`sales_daily`**: one row per item, store and day, d_1 to d_1913. Raw: keeps the zeros before
each item's first sale (21.2% of the rows).

| Column | Type | Meaning |
|---|---|---|
| `item_id` | String | e.g. `FOODS_3_090` |
| `store_id` | String | `CA_1` to `CA_4`, `TX_1` to `TX_3`, `WI_1` to `WI_3` |
| `d` | String | `d_1` to `d_1913` (text, so filter on `date`) |
| `date` | Date | 2011-01-29 to 2016-04-24 |
| `sales` | Int32 | units sold that day |

**`calendar`**: one row per day, d_1 to d_1969. It covers the forecast window too: events and
SNAP days are known in advance.

| Column | Type | Meaning |
|---|---|---|
| `date`, `d` | Date, String | the day |
| `wm_yr_wk` | UInt32 | Walmart week, the key to join `prices` |
| `weekday`, `wday`, `month`, `year` | | `wday` 1 = Saturday |
| `event_name_1`, `event_type_1` | Nullable(String) | e.g. `SuperBowl`, `Sporting`. **NULL = no event** |
| `event_name_2`, `event_type_2` | Nullable(String) | a second event the same day, rare |
| `snap_CA`, `snap_TX`, `snap_WI` | UInt8 | 1 = food-stamp (SNAP) day in that state. Use the store's state |

**`prices`**: one row per listed item, store and week.

| Column | Type | Meaning |
|---|---|---|
| `store_id`, `item_id` | String | |
| `wm_yr_wk` | UInt32 | join with `calendar.wm_yr_wk` |
| `sell_price` | Nullable(Float64) | dollars. **No row = not listed that week: a LEFT JOIN gives NULL, never 0** |

### Added by Dev 1

**`sales_clean`** (view): the same columns as `sales_daily`, starting at each item's first sale.
Intermittent zeros after the launch are kept. **Train on this.**

**`series`**: one row per item and store.

| Column | Type | Meaning |
|---|---|---|
| `id` | String | `FOODS_3_090_CA_1_validation`, the submission id |
| `item_id`, `store_id` | String | |
| `dept_id`, `cat_id`, `state_id` | String | the hierarchy: `FOODS_3`, `FOODS`, `CA` (needed for WRMSSE) |
| `row_num` | UInt32 | the submission row order |
| `first_sale_d`, `first_sale_date` | Nullable | the launch: first day with a sale |

**`sales_wide`**: one row per series with `sales Array(Int32)`, 1,913 values, d_1 first, plus the
same `id`, hierarchy and `row_num` columns as `series`. The fastest way to build Timestral batches
(query 1).

**`weights`**: official M5 weights (`weights_validation.csv`).

| Column | Type | Meaning |
|---|---|---|
| `level_id` | String | `Level1` (total) to `Level12` (item × store) |
| `agg_level_1`, `agg_level_2` | String | the group, `X` when unused. Level12: item_id, store_id |
| `dollar_sales` | Float64 | dollar sales over d_1886 to d_1913 |
| `weight` | Float64 | the weights of each level sum to 1, so WRMSSE = (sum over the 12 levels) / 12 |

The 12 levels, as (`agg_level_1`, `agg_level_2`): 1 total (`Total`, `X`) · 2 state · 3 store ·
4 category · 5 department · 6 state × category · 7 state × department · 8 store × category ·
9 store × department · 10 item · **11 (state, item)** · **12 (item, store)**. Watch the order:
level 11 puts the state first, level 12 puts the item first.

For Level12, `dollar_sales` is exactly the revenue of each item and store over the last 28 days
(checked against sales × prices). That gives Dev 3 a ready-made ranking for the "high-revenue
items" rule (query 9).

**`sales_test`**: the test window, d_1914 to d_1941, same columns as `sales_daily`. **Rule A: read
it only to score the final forecast after it is made.** The agent user is refused by ClickHouse.

### Outputs

**`forecasts`**: Dev 2. One row per item, store, forecast day and run.

| Column | Type | Meaning |
|---|---|---|
| `item_id`, `store_id`, `d` | String | `d` = the forecast day, d_1886..d_1913 (holdout) or d_1914..d_1941 |
| `model` | String | **with the model size**, e.g. `timestral-209M` (the organizers require it), `naive_7d` |
| `q10`, `median`, `q90` | Float64 | |
| `created_at` | DateTime | filled in for you (UTC). Several runs pile up: take the latest (query 3) |

**`backtest`**: Dev 2. One row per scored item and store, or one row per run with
`item_id = store_id = 'ALL'`.

| Column | Type | Meaning |
|---|---|---|
| `item_id`, `store_id`, `model` | String | |
| `mae`, `rmse` | Float64 | proxy metrics |
| `wrmsse` | Nullable(Float64) | official M5 metric, for the 'ALL' rows |
| `created_at` | DateTime | filled in for you |
| `note` | String | which window: `holdout d_1886-d_1913` or `test window d_1914-d_1941` |

**`decisions`**: Dev 3. One row per recommended order.

| Column | Type | Meaning |
|---|---|---|
| `run_id` | String | the agent run. Suggestion: use the Langfuse trace id, so each decision links to its trace |
| `item_id`, `store_id` | String | |
| `recommended_order` | Int32 | units, from `compute_order` or SQL, never computed by the LLM (rule B) |
| `rule` | String | e.g. `q90` or `median` |
| `stock_assumed` | Float64 | **assumed** opening stock (rule C), not real data |
| `reasoning` | String | the Drafter's text |
| `approved` | Nullable(Bool) | **NULL = waiting for a human** (rule 5), then true or false |
| `created_at` | DateTime | filled in for you |

**`data_checks`**: Dev 1's 10 checks and 6 cleaning decisions, also in `data_pipeline/CLEANING.md`.

**`m5_scratch`** (database): free space to create test tables with `m5_team`.

## Users

| | `m5_team` (the developers) | `m5_agent` (the agents' tools) |
|---|---|---|
| Read sales, calendar, prices, forecasts | yes | yes |
| Read `sales_test` | yes, for the final score | **no** (rule A) |
| Write `forecasts`, `backtest` | yes | no |
| Insert into `decisions` | yes | yes |
| Approve a decision | yes | **no** (rule 5) |
| Empty or drop the data tables | no | no |

The credentials are in the `.env` Dev 1 sent you privately. Never commit them.

## Ready-to-use queries

**1. Timestral batch for the holdout run**: each series from its first sale to d_1885.
`history[k]` is day `d_(first_index + k - 1)`, and forecast step h is day `d_(1885 + h)`.

```sql
SELECT item_id, store_id, first_index,
       arraySlice(sales, first_index, 1885 - first_index + 1) AS history
FROM (SELECT item_id, store_id, sales, arrayFirstIndex(x -> x > 0, sales) AS first_index
      FROM m5.sales_wide)
WHERE first_index BETWEEN 1 AND 1885
```

For the final run (train to d_1913), use `arraySlice(sales, first_index) AS history` and
`WHERE first_index >= 1`. Forecast step h is then day `d_(1913 + h)`.

**2. Write forecasts** (Python):

```python
from ch import get_client

rows = [["FOODS_3_090", "CA_1", "d_1886", "timestral-209M", 80.0, 95.0, 112.0], ...]
get_client().insert("m5.forecasts", rows,
                    column_names=["item_id", "store_id", "d", "model", "q10", "median", "q90"])
```

**3. Score the holdout** (latest run of each model):

```sql
SELECT f.model,
       avg(abs(f.median - s.sales)) AS mae,
       sqrt(avg(pow(f.median - s.sales, 2))) AS rmse,
       count() AS n
FROM m5.sales_daily AS s
INNER JOIN (
    SELECT model, item_id, store_id, d, argMax(median, created_at) AS median
    FROM m5.forecasts GROUP BY model, item_id, store_id, d
) AS f ON s.item_id = f.item_id AND s.store_id = f.store_id AND s.d = f.d
WHERE s.date BETWEEN '2016-03-28' AND '2016-04-24'
GROUP BY f.model
```

**4. Final score**: the same query with `m5.sales_test` in place of `m5.sales_daily` and
`WHERE s.date BETWEEN '2016-04-25' AND '2016-05-22'`. Only once the forecast is final.

**5. One series with its calendar and price.** The price is NULL before the listing, and the
Super Bowl falls on a SNAP day:

```sql
SELECT s.d, s.date, s.sales, c.event_name_1, c.snap_CA, p.sell_price
FROM m5.sales_daily AS s
INNER JOIN m5.calendar AS c ON s.date = c.date
LEFT JOIN (SELECT wm_yr_wk, sell_price FROM m5.prices
           WHERE item_id = 'HOBBIES_1_003' AND store_id = 'CA_1') AS p ON p.wm_yr_wk = c.wm_yr_wk
WHERE s.item_id = 'HOBBIES_1_003' AND s.store_id = 'CA_1'
  AND s.date BETWEEN '2014-01-30' AND '2014-02-02'
ORDER BY s.date
```

| d | date | sales | event_name_1 | snap_CA | sell_price |
|---|---|---|---|---|---|
| d_1098 | 2014-01-30 | 0 | NULL | 0 | NULL |
| d_1099 | 2014-01-31 | 0 | NULL | 0 | NULL |
| d_1100 | 2014-02-01 | 0 | NULL | 1 | 2.97 |
| d_1101 | 2014-02-02 | 0 | SuperBowl | 1 | 2.97 |

Filter `prices` inside the subquery as above: ClickHouse loads the right-hand table of a join
into memory, so a filtered subquery is faster than the whole 6.8M-row table.

**6. Events in the forecast window**: Pesach End (Apr 30), Orthodox Easter (May 1),
Cinco De Mayo (May 5), Mother's day (May 8). SNAP days in California: May 1 to 10.

```sql
SELECT d, date, weekday, event_name_1, event_type_1, snap_CA, snap_TX, snap_WI
FROM m5.calendar
WHERE date BETWEEN '2016-04-25' AND '2016-05-22' AND event_name_1 IS NOT NULL
ORDER BY date
```

**7. Orders waiting for a human:**

```sql
SELECT run_id, item_id, store_id, recommended_order, rule, stock_assumed, reasoning, created_at
FROM m5.decisions WHERE approved IS NULL ORDER BY created_at DESC
```

**8. Approve an order** (as `m5_team`, a human action; the agent user is refused):

```python
get_client().command(
    "ALTER TABLE m5.decisions UPDATE approved = true "
    "WHERE run_id = 'run-001' AND item_id = 'FOODS_3_090' AND store_id = 'CA_1'",
    settings={"mutations_sync": 1},  # wait until the update is applied
)
```

**9. The highest-revenue items and stores** (dollar sales over d_1886 to d_1913):

```sql
SELECT agg_level_1 AS item_id, agg_level_2 AS store_id, dollar_sales
FROM m5.weights WHERE level_id = 'Level12'
ORDER BY dollar_sales DESC LIMIT 10
```

**10. The latest data checks:**

```sql
SELECT check_name, status, detail FROM m5.data_checks
WHERE run_at = (SELECT max(run_at) FROM m5.data_checks)
```
