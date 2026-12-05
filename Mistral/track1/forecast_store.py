#!/usr/bin/env python3
"""Publish the naive_7d forecast and expose read-only forecast helpers."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import certifi

from data_pipeline.ch import get_client, load_env_file


MODEL = "naive_7d"
SERIES_COUNT = 30_490
HORIZON = 28
TRAIN_END = 1913
FORECAST_START = TRAIN_END + 1
REPO_DIR = Path(__file__).resolve().parents[2]
FORECAST_COLUMNS = ["item_id", "store_id", "d", "model", "q10", "median", "q90"]


def _client(agent: bool):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    return get_client(agent=agent)


def get_forecast(
    item_id: str, store_id: str, model: str = MODEL, client=None
) -> list[dict[str, Any]]:
    """Return the latest complete 28-day forecast; defaults to the restricted agent user."""
    client = client or _client(agent=True)
    rows = client.query(
        """
        SELECT d, argMax(q10, created_at), argMax(median, created_at),
               argMax(q90, created_at)
        FROM m5.forecasts
        WHERE item_id = {item_id:String} AND store_id = {store_id:String}
          AND model = {model:String}
          AND created_at = (
              SELECT max(created_at) FROM m5.forecasts WHERE model = {model:String}
          )
          AND toUInt32(replaceOne(d, 'd_', '')) BETWEEN {start:UInt32}
                                                       AND {end:UInt32}
        GROUP BY d
        ORDER BY toUInt32(replaceOne(d, 'd_', ''))
        """,
        parameters={
            "item_id": item_id,
            "store_id": store_id,
            "model": model,
            "start": FORECAST_START,
            "end": FORECAST_START + HORIZON - 1,
        },
    ).result_rows
    expected_days = list(range(FORECAST_START, FORECAST_START + HORIZON))
    actual_days = [int(day.removeprefix("d_")) for day, *_ in rows]
    if actual_days != expected_days:
        raise ValueError(
            f"Latest {model} run is incomplete for {item_id}/{store_id}: "
            f"expected {HORIZON} forecast days, found {len(rows)}"
        )
    return [
        {"d": day, "q10": q10, "median": median, "q90": q90}
        for day, q10, median, q90 in rows
    ]


def get_backtest_error(
    item_id: str, store_id: str, model: str = MODEL, client=None
) -> dict[str, Any]:
    """Return per-series MAE/RMSE and the model-wide holdout WRMSSE."""
    client = client or _client(agent=True)
    series_rows = client.query(
        """
        SELECT mae, rmse, note, created_at
        FROM m5.backtest
        WHERE item_id = {item_id:String} AND store_id = {store_id:String}
          AND model = {model:String}
        ORDER BY created_at DESC
        LIMIT 1
        """,
        parameters={"item_id": item_id, "store_id": store_id, "model": model},
    ).result_rows
    if not series_rows:
        raise LookupError(
            f"No per-series backtest score found for {item_id}/{store_id} ({model})"
        )
    mae, rmse, note, created_at = series_rows[0]
    aggregate_rows = client.query(
        """
        SELECT wrmsse
        FROM m5.backtest
        WHERE item_id = 'ALL' AND store_id = 'ALL' AND model = {model:String}
          AND wrmsse IS NOT NULL AND note LIKE 'holdout%'
        ORDER BY created_at DESC
        LIMIT 1
        """,
        parameters={"model": model},
    ).result_rows
    if not aggregate_rows:
        raise LookupError(f"No holdout WRMSSE found for model {model}")
    wrmsse = aggregate_rows[0][0]
    return {
        "model": model,
        "item_id": item_id,
        "store_id": store_id,
        "mae": mae,
        "rmse": rmse,
        "wrmsse": wrmsse,
        "note": note,
        "created_at": created_at,
    }


def publish_naive_forecast(client, output_path: Path) -> dict[str, Any]:
    """Forecast d_1914-d_1941 from the final seven observed training days only."""
    records = client.query(
        """
        SELECT item_id, store_id, arraySlice(sales, {start:UInt32}, 7)
        FROM m5.sales_wide
        WHERE arrayFirstIndex(x -> x > 0, sales) BETWEEN 1 AND {last_history_day:UInt32}
        ORDER BY row_num
        """,
        parameters={
            "start": TRAIN_END - 6,
            "last_history_day": TRAIN_END - 6,
        },
    ).result_rows
    if len(records) != SERIES_COUNT:
        raise ValueError(
            f"Expected {SERIES_COUNT} eligible series, found {len(records)}"
        )
    for item_id, store_id, history in records:
        if len(history) != 7 or any(int(value) < 0 for value in history):
            raise ValueError(f"Invalid final-week history for {item_id}/{store_id}")

    latest = client.query(
        "SELECT max(created_at) FROM m5.forecasts WHERE model = {model:String}",
        parameters={"model": MODEL},
    ).result_rows[0][0]
    run_at = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    if latest is not None and run_at <= latest:
        run_at = latest + timedelta(seconds=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    inserted = 0
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FORECAST_COLUMNS)
        writer.writeheader()
        rows = []
        for item_id, store_id, history in records:
            history = [int(value) for value in history]
            for step in range(HORIZON):
                value = history[step % 7]
                day = FORECAST_START + step
                writer.writerow(
                    {
                        "item_id": item_id,
                        "store_id": store_id,
                        "d": f"d_{day}",
                        "model": MODEL,
                        "q10": value,
                        "median": value,
                        "q90": value,
                    }
                )
                rows.append(
                    (
                        item_id,
                        store_id,
                        f"d_{day}",
                        MODEL,
                        value,
                        value,
                        value,
                        run_at,
                    )
                )
                if len(rows) == 20_000:
                    client.insert(
                        "m5.forecasts",
                        rows,
                        column_names=FORECAST_COLUMNS + ["created_at"],
                    )
                    inserted += len(rows)
                    rows.clear()
        if rows:
            client.insert(
                "m5.forecasts",
                rows,
                column_names=FORECAST_COLUMNS + ["created_at"],
            )
            inserted += len(rows)

    expected = SERIES_COUNT * HORIZON
    if inserted != expected:
        raise ValueError(f"Inserted {inserted} rows; expected {expected}")
    persisted = client.query(
        """
        SELECT count()
        FROM m5.forecasts
        WHERE model = {model:String}
          AND created_at = (
              SELECT max(created_at) FROM m5.forecasts WHERE model = {model:String}
          )
        """,
        parameters={"model": MODEL},
    ).result_rows[0][0]
    if persisted != expected:
        raise RuntimeError(
            f"Forecast run persisted {persisted} rows; expected {expected}"
        )
    return {
        "model": MODEL,
        "train_end_day": TRAIN_END,
        "forecast_start_day": FORECAST_START,
        "forecast_end_day": FORECAST_START + HORIZON - 1,
        "series_count": SERIES_COUNT,
        "forecast_points": expected,
        "created_at": str(
            client.query(
                """
                SELECT max(created_at) FROM m5.forecasts
                WHERE model = {model:String}
                """,
                parameters={"model": MODEL},
            ).result_rows[0][0]
        ),
        "forecast_file": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file", type=Path, default=REPO_DIR / ".env",
        help="Local credential file (never committed).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Local CSV path for the forecasts, not to be committed.",
    )
    args = parser.parse_args()
    try:
        load_env_file(args.env_file)
        report = publish_naive_forecast(_client(agent=False), args.output)
    except (OSError, RuntimeError, ValueError, LookupError) as error:
        print(f"Forecast publish failed: {error}", file=sys.stderr)
        return 1
    import json

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
