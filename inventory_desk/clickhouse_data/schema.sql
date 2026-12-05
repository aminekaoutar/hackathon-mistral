-- Track 1, task 1.1: the ClickHouse tables of the team contract, all in the m5 database.
-- Create and fill them with: python -m inventory_desk.clickhouse_data.load_data
--
-- The seven contract tables are sales_daily, calendar, prices, forecasts, backtest,
-- data_checks and decisions. Dev 1 also adds series, sales_wide, sales_test, weights and the
-- view sales_clean. They add tables, and change no contract name or column.
--
-- d is text ('d_1885'), so text comparisons on it are wrong: d <= 'd_1885' drops d_2, d_19,
-- d_189 and more. Filter windows on date instead. The time split is train up to 2016-03-27
-- (d_1885), holdout 2016-03-28 to 2016-04-24 (d_1886 to d_1913), forecast 2016-04-25 to
-- 2016-05-22 (d_1914 to d_1941).

CREATE DATABASE IF NOT EXISTS m5;

-- ======================= Raw data, refilled by load_data.py =======================

-- One row per item, store and day, d_1 to d_1913 (2011-01-29 to 2016-04-24).
-- Raw: keeps the zeros before each item's first sale. Train on sales_clean instead.
CREATE TABLE IF NOT EXISTS m5.sales_daily (
    item_id  LowCardinality(String),
    store_id LowCardinality(String),
    d        LowCardinality(String),
    date     Date,
    sales    Int32
) ENGINE = MergeTree ORDER BY (item_id, store_id, d);

-- One row per day, d_1 to d_1969 (2011-01-29 to 2016-06-19). Events and SNAP days are known
-- in advance, so the calendar covers the forecast window too. No event = NULL (the CSV says NA).
-- The new calendar.csv has no d column: load_data.py rebuilds it from the date.
CREATE TABLE IF NOT EXISTS m5.calendar (
    date         Date,
    wm_yr_wk     UInt32,
    weekday      LowCardinality(String),
    wday         UInt8,
    month        UInt8,
    year         UInt16,
    d            LowCardinality(String),
    event_name_1 Nullable(String),
    event_type_1 Nullable(String),
    event_name_2 Nullable(String),
    event_type_2 Nullable(String),
    snap_CA      UInt8,
    snap_TX      UInt8,
    snap_WI      UInt8
) ENGINE = MergeTree ORDER BY date;

-- One row per listed item, store and week, as in sell_prices.csv. A week with no row means the
-- item was not listed: sell_price is Nullable, so a LEFT JOIN gives NULL there, never 0.
CREATE TABLE IF NOT EXISTS m5.prices (
    store_id   LowCardinality(String),
    item_id    LowCardinality(String),
    wm_yr_wk   UInt32,
    sell_price Nullable(Float64)
) ENGINE = MergeTree ORDER BY (item_id, store_id, wm_yr_wk);

-- Extra: one row per item and store.
--   id          item_id + '_' + store_id + '_validation', the old sample-submission id
--   row_num     row order of sales_train_validation.csv, which is the submission order
--   dept_id, cat_id, state_id  the hierarchy, needed for the WRMSSE aggregation levels
--   first_sale  first day with a sale, NULL if the item never sold up to d_1913
CREATE TABLE IF NOT EXISTS m5.series (
    id              String,
    item_id         LowCardinality(String),
    dept_id         LowCardinality(String),
    cat_id          LowCardinality(String),
    store_id        LowCardinality(String),
    state_id        LowCardinality(String),
    row_num         UInt32,
    first_sale_d    Nullable(String),
    first_sale_date Nullable(Date)
) ENGINE = MergeTree ORDER BY (item_id, store_id);

-- Extra: one array of the 1,913 daily sales per series (d_1 first), the staging table that
-- sales_daily is unpivoted from. Handy as a Timestral batch: arraySlice(sales, 1, 1885) is the
-- holdout training window, sales itself the forecast-window training data.
CREATE TABLE IF NOT EXISTS m5.sales_wide (
    id       String,
    item_id  LowCardinality(String),
    dept_id  LowCardinality(String),
    cat_id   LowCardinality(String),
    store_id LowCardinality(String),
    state_id LowCardinality(String),
    row_num  UInt32,
    sales    Array(Int32)
) ENGINE = MergeTree ORDER BY (item_id, store_id);

-- Extra: the test window, d_1914 to d_1941, from sales_test_validation.csv. Rule A: read it only
-- to score the final forecast after it is made. No tool, agent or model reads this table.
CREATE TABLE IF NOT EXISTS m5.sales_test (
    item_id  LowCardinality(String),
    store_id LowCardinality(String),
    d        LowCardinality(String),
    date     Date,
    sales    Int32
) ENGINE = MergeTree ORDER BY (item_id, store_id, d);

-- Extra: official M5 weights of the validation phase (weights_validation.csv), for WRMSSE.
-- They are the dollar sales of d_1886 to d_1913, the right weights for scoring d_1914 to d_1941.
-- weights_evaluation.csv is not loaded: it comes from the test-window sales (rule A).
CREATE TABLE IF NOT EXISTS m5.weights (
    level_id     LowCardinality(String),
    agg_level_1  String,
    agg_level_2  String,
    dollar_sales Float64,
    weight       Float64
) ENGINE = MergeTree ORDER BY (level_id, agg_level_1, agg_level_2);

-- Extra: training input for Timestral (task 1.4). Same columns as sales_daily, without the
-- zeros before each item's first sale. Intermittent zeros after the launch are kept.
CREATE OR REPLACE VIEW m5.sales_clean AS
SELECT s.item_id, s.store_id, s.d, s.date, s.sales
FROM m5.sales_daily AS s
INNER JOIN m5.series AS f ON s.item_id = f.item_id AND s.store_id = f.store_id
WHERE s.date >= f.first_sale_date;

-- ======================= Outputs, written by the team, never emptied =======================

-- Dev 2. One row per item, store, forecast day and run. Put the model size in model, for example
-- 'timestral-209M': the organizers require it. naive_7d for the baseline.
CREATE TABLE IF NOT EXISTS m5.forecasts (
    item_id    LowCardinality(String),
    store_id   LowCardinality(String),
    d          LowCardinality(String),
    model      LowCardinality(String),
    q10        Float64,
    median     Float64,
    q90        Float64,
    created_at DateTime DEFAULT now()
) ENGINE = MergeTree ORDER BY (item_id, store_id, d);

-- Dev 2. item_id = store_id = 'ALL' for a row that scores a whole run. note is an extra column
-- that says which window was scored, for example 'holdout d_1886-d_1913' or
-- 'test window d_1914-d_1941' (task 2.5).
CREATE TABLE IF NOT EXISTS m5.backtest (
    item_id    LowCardinality(String),
    store_id   LowCardinality(String),
    model      LowCardinality(String),
    mae        Float64,
    rmse       Float64,
    wrmsse     Nullable(Float64),
    created_at DateTime DEFAULT now(),
    note       String DEFAULT ''
) ENGINE = MergeTree ORDER BY (item_id, store_id, model, created_at);

-- Dev 1. status is pass, warn or fail for a check, and decision for a cleaning decision.
CREATE TABLE IF NOT EXISTS m5.data_checks (
    check_name LowCardinality(String),
    status     LowCardinality(String),
    detail     String,
    run_at     DateTime DEFAULT now()
) ENGINE = MergeTree ORDER BY (run_at, check_name);

-- Dev 3. approved is NULL while the order waits for a human (rule 5), then true or false.
-- stock_assumed is the assumed opening stock (rule C), never real stock data.
CREATE TABLE IF NOT EXISTS m5.decisions (
    run_id            String,
    item_id           LowCardinality(String),
    store_id          LowCardinality(String),
    recommended_order Int32,
    rule              LowCardinality(String),
    stock_assumed     Float64,
    reasoning         String,
    approved          Nullable(Bool) DEFAULT NULL,
    created_at        DateTime DEFAULT now()
) ENGINE = MergeTree ORDER BY (item_id, store_id, created_at);
