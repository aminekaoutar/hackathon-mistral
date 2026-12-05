"""Task 1.2: load the M5 CSV files from data/m5/ (or M5_DATA_DIR) into ClickHouse, following the team contract.

    python -m inventory_desk.clickhouse_data.load_data

Needs CLICKHOUSE_HOST, CLICKHOUSE_USER and CLICKHOUSE_PASSWORD. Creates the tables of
schema.sql, then empties and refills the raw-data tables, so running it twice gives the same
result. It never touches the outputs (forecasts, backtest, data_checks, decisions).

Sales come from sales_train_validation.csv (d_1 to d_1913). The test window d_1914 to d_1941
(sales_test_validation.csv) goes to its own table, sales_test, and nowhere else (rule A).
"""

import time

import numpy as np
import pandas as pd

from inventory_desk.clickhouse_data.ch import DATA_DIR, FIRST_DAY, LAST_TRAIN_D, TEST_DAYS, TRACK_DIR, d_to_date, get_client, run_sql_file

RAW_TABLES = ["sales_daily", "calendar", "prices", "series", "sales_wide", "sales_test", "weights"]
ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLUMNS = [
    "date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_CA", "snap_TX", "snap_WI",
]


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.0f}s] {message}", flush=True)


def load_calendar(client) -> int:
    calendar = pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"])
    # The new calendar.csv has no d column: rebuild it from the date (d_1 = 2011-01-29).
    calendar["d"] = "d_" + ((calendar["date"] - pd.Timestamp(FIRST_DAY)).dt.days + 1).astype(str)
    calendar["date"] = calendar["date"].dt.date
    # The CSV writes "no event" as NA, which pandas reads as missing: store it as NULL.
    calendar = calendar[CALENDAR_COLUMNS].astype(object)
    calendar = calendar.where(calendar.notna(), None)
    client.insert("m5.calendar", calendar.values.tolist(), column_names=CALENDAR_COLUMNS)
    return len(calendar)


def load_sales_wide(client) -> int:
    """One row per series with its 1,913 daily sales as an array, in the file's row order."""
    expected_days = [f"d_{day}" for day in range(1, LAST_TRAIN_D + 1)]
    columns = ["id", *ID_COLUMNS, "row_num", "sales"]
    row_num = 0
    for chunk in pd.read_csv(DATA_DIR / "sales_train_validation.csv", chunksize=2000):
        day_columns = [column for column in chunk.columns if column.startswith("d_")]
        if day_columns != expected_days:
            raise ValueError(f"expected d_1..d_{LAST_TRAIN_D} in order, got {day_columns[:3]}..{day_columns[-3:]}")
        sales_matrix = chunk[day_columns].to_numpy(dtype=np.int32)  # signed: the checks look for negatives
        rows = []
        for ids, sales in zip(chunk[ID_COLUMNS].itertuples(index=False), sales_matrix):
            # The new file has no id column: rebuild the old sample-submission id.
            rows.append([f"{ids.item_id}_{ids.store_id}_validation", *ids, row_num, sales.tolist()])
            row_num += 1
        client.insert("m5.sales_wide", rows, column_names=columns)
    return row_num


def unpivot_sales_daily(client) -> None:
    """Wide to long inside ClickHouse: element k of the array is day d_k."""
    client.command(f"""
        INSERT INTO m5.sales_daily (item_id, store_id, d, date, sales)
        SELECT item_id, store_id,
               concat('d_', toString(day_number)),
               toDate('{FIRST_DAY}') + (day_number - 1),
               day_sales
        FROM m5.sales_wide
        ARRAY JOIN sales AS day_sales, arrayEnumerate(sales) AS day_number
    """)


def build_series(client) -> None:
    client.command(f"""
        INSERT INTO m5.series
            (id, item_id, dept_id, cat_id, store_id, state_id, row_num, first_sale_d, first_sale_date)
        SELECT id, item_id, dept_id, cat_id, store_id, state_id, row_num,
               if(first_index = 0, NULL, concat('d_', toString(first_index))),
               if(first_index = 0, NULL, toDate('{FIRST_DAY}') + (first_index - 1))
        FROM (SELECT *, arrayFirstIndex(x -> x > 0, sales) AS first_index FROM m5.sales_wide)
    """)


def load_sales_test(client) -> int:
    wide = pd.read_csv(DATA_DIR / "sales_test_validation.csv")
    day_columns = [f"d_{day}" for day in TEST_DAYS]
    if [column for column in wide.columns if column.startswith("d_")] != day_columns:
        raise ValueError("sales_test_validation.csv should hold d_1914..d_1941 in order")
    long = wide.melt(id_vars=["item_id", "store_id"], value_vars=day_columns, var_name="d", value_name="sales")
    long["date"] = long["d"].map({d: d_to_date(d) for d in day_columns})
    long["sales"] = long["sales"].astype(np.int32)
    client.insert_df("m5.sales_test", long[["item_id", "store_id", "d", "date", "sales"]])
    return len(long)


def load_prices(client) -> int:
    total = 0
    for chunk in pd.read_csv(DATA_DIR / "sell_prices.csv", chunksize=500_000):
        chunk["sell_price"] = chunk["sell_price"].round(2)
        client.insert_df("m5.prices", chunk[["store_id", "item_id", "wm_yr_wk", "sell_price"]])
        total += len(chunk)
    return total


def load_weights(client) -> int:
    weights = pd.read_csv(
        DATA_DIR / "weights_validation.csv",
        dtype={"Agg_Level_1": str, "Agg_Level_2": str},
        keep_default_na=False,
    )
    weights.columns = ["level_id", "agg_level_1", "agg_level_2", "dollar_sales", "weight"]
    client.insert_df("m5.weights", weights)
    return len(weights)


def main() -> None:
    started = time.time()
    client = get_client()
    run_sql_file(client, TRACK_DIR / "schema.sql")
    for table in RAW_TABLES:
        client.command(f"TRUNCATE TABLE m5.{table}")
    log("tables created, raw tables emptied", started)

    log(f"calendar: {load_calendar(client):,} days", started)
    log(f"sales_wide: {load_sales_wide(client):,} series", started)
    unpivot_sales_daily(client)
    log("sales_daily: unpivoted", started)
    build_series(client)
    log("series: built", started)
    log(f"sales_test: {load_sales_test(client):,} rows", started)
    log(f"weights: {load_weights(client):,} rows", started)
    log(f"prices: {load_prices(client):,} rows", started)

    counts = client.query("""
        SELECT (SELECT count() FROM m5.sales_daily), (SELECT count() FROM m5.series),
               (SELECT count() FROM m5.calendar), (SELECT count() FROM m5.prices),
               (SELECT count() FROM m5.sales_test), (SELECT count() FROM m5.weights)
    """).result_rows[0]
    names = ["sales_daily", "series", "calendar", "prices", "sales_test", "weights"]
    log("done: " + ", ".join(f"{name} {count:,}" for name, count in zip(names, counts)), started)
    print("Next: python -m inventory_desk.clickhouse_data.checks")


if __name__ == "__main__":
    main()
