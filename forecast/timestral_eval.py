#!/usr/bin/env python3
"""Run Timestral on an M5 CSV holdout or forecast window."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from timestral import TimestralForecaster


# M5 CSV files: M5_DATA_DIR if set, else data/m5/, else data/ (same rule as data/ch.py).
_DATA = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = Path(os.environ["M5_DATA_DIR"]) if os.environ.get("M5_DATA_DIR") else next(
    (d for d in (_DATA / "m5", _DATA) if (d / "sales_train_validation.csv").exists()), _DATA / "m5"
)
DEFAULT_SALES = DATA_DIR / "sales_train_validation.csv"
DEFAULT_MODEL = "mistralai/Timestral-209M"
HORIZON = 28
HOLDOUT_TRAIN_DAYS = 1885
FORECAST_TRAIN_DAYS = 1913


def _forecast_batch(
    forecaster: TimestralForecaster,
    contexts: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context = np.asarray(contexts, dtype=np.float32)
    forecast = forecaster.forecast(context, prediction_length=HORIZON)
    result = tuple(
        forecast.quantile(level)[:, 0, :].detach().cpu().numpy()
        for level in (0.1, 0.5, 0.9)
    )
    q10, median, q90 = result
    if not all(np.isfinite(values).all() for values in result):
        raise ValueError("Timestral returned non-finite forecast values")
    if np.any(q10 > median) or np.any(median > q90):
        raise ValueError("Timestral quantiles are not ordered q10 <= median <= q90")
    return q10, median, q90


def evaluate(
    sales_path: Path,
    output_path: Path,
    report_path: Path | None,
    model_id: str = DEFAULT_MODEL,
    mode: str = "holdout",
    item_id: str | None = None,
    store_id: str | None = None,
    limit: int | None = 1,
    batch_size: int = 8,
) -> dict[str, Any]:
    if mode not in {"holdout", "forecast"}:
        raise ValueError("mode must be holdout or forecast")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if store_id and not item_id:
        raise ValueError("--store-id requires --item-id")

    train_days = HOLDOUT_TRAIN_DAYS if mode == "holdout" else FORECAST_TRAIN_DAYS
    target_start = train_days + 1
    target_columns = (
        [f"d_{day}" for day in range(target_start, target_start + HORIZON)]
        if mode == "holdout"
        else []
    )
    history_columns = [f"d_{day}" for day in range(1, train_days + 1)]
    required_columns = set(history_columns + target_columns)

    forecaster = TimestralForecaster.from_pretrained(model_id)
    model_name = model_id.rsplit("/", 1)[-1].replace("Timestral-", "timestral-")
    started_at = time.perf_counter()
    series_count = 0
    forecast_points = 0
    absolute_error = 0.0
    squared_error = 0.0
    batch: list[tuple[str, str, list[int], list[int] | None]] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with sales_path.open(newline="", encoding="utf-8") as sales_file, output_path.open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        reader = csv.DictReader(sales_file)
        if reader.fieldnames is None:
            raise ValueError(f"{sales_path} has no CSV header")
        missing = sorted(required_columns.difference(reader.fieldnames))
        if missing:
            raise ValueError(
                f"{sales_path} is missing required columns: {', '.join(missing)}"
            )

        writer = csv.DictWriter(
            output_file,
            fieldnames=["item_id", "store_id", "d", "model", "q10", "median", "q90"]
            + (["actual"] if mode == "holdout" else []),
        )
        writer.writeheader()

        def flush_batch() -> None:
            nonlocal series_count, forecast_points, absolute_error, squared_error
            if not batch:
                return

            q10, median, q90 = _forecast_batch(
                forecaster, [record[2] for record in batch]
            )
            for index, (series_item, series_store, _, actual) in enumerate(batch):
                for step in range(HORIZON):
                    forecast_row: dict[str, str | int | float] = {
                        "item_id": series_item,
                        "store_id": series_store,
                        "d": target_start + step,
                        "model": model_name,
                        "q10": float(q10[index, step]),
                        "median": float(median[index, step]),
                        "q90": float(q90[index, step]),
                    }
                    if actual is not None:
                        observed = actual[step]
                        forecast_row["actual"] = observed
                        error = float(median[index, step]) - observed
                        absolute_error += abs(error)
                        squared_error += error * error
                        forecast_points += 1
                    writer.writerow(forecast_row)
                series_count += 1
            batch.clear()

        for row_number, row in enumerate(reader, start=2):
            if item_id is not None and row["item_id"] != item_id:
                continue
            if store_id is not None and row["store_id"] != store_id:
                continue

            try:
                history = [int(row[column]) for column in history_columns]
                actual = (
                    [int(row[column]) for column in target_columns]
                    if mode == "holdout"
                    else None
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid or missing sales value on CSV row {row_number}"
                ) from error

            batch.append((row["item_id"], row["store_id"], history, actual))
            if len(batch) >= batch_size:
                flush_batch()
            if limit is not None and series_count + len(batch) >= limit:
                break

        flush_batch()

    if series_count == 0:
        raise ValueError("No matching item-store series were found")

    elapsed_seconds = time.perf_counter() - started_at
    report: dict[str, Any] = {
        "model": model_name,
        "model_id": model_id,
        "mode": mode,
        "train_end_day": train_days,
        "forecast_start_day": target_start,
        "forecast_end_day": target_start + HORIZON - 1,
        "series_count": series_count,
        "horizon": HORIZON,
        "forecast_file": str(output_path),
        "inference_seconds": round(elapsed_seconds, 3),
    }
    if mode == "holdout":
        report.update(
            {
                "holdout_points": forecast_points,
                "mae": absolute_error / forecast_points,
                "rmse": math.sqrt(squared_error / forecast_points),
                "metric_note": "MAE/RMSE are proxy metrics, not official WRMSSE.",
            }
        )
    rendered = json.dumps(report, indent=2)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, default=DEFAULT_SALES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=("holdout", "forecast"), default="holdout")
    parser.add_argument("--item-id")
    parser.add_argument("--store-id")
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Maximum series to forecast; use 30490 for all M5 series.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    try:
        evaluate(
            args.sales,
            args.output,
            args.report,
            args.model,
            args.mode,
            args.item_id,
            args.store_id,
            args.limit,
            args.batch_size,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Timestral evaluation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
