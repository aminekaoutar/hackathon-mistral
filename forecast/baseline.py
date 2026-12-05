#!/usr/bin/env python3
"""Evaluate a 7-day seasonal-naive forecast on an M5 CSV holdout."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Sequence


# M5 CSV files: M5_DATA_DIR if set, else data/m5/, else data/ (same rule as data/ch.py).
_DATA = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = Path(os.environ["M5_DATA_DIR"]) if os.environ.get("M5_DATA_DIR") else next(
    (d for d in (_DATA / "m5", _DATA) if (d / "sales_train_validation.csv").exists()), _DATA / "m5"
)
DEFAULT_INPUT = DATA_DIR / "sales_train_validation.csv"


def seasonal_naive(history: Sequence[int], horizon: int, season: int = 7) -> list[int]:
    if season <= 0:
        raise ValueError("season must be positive")
    if len(history) < season:
        raise ValueError(f"history must contain at least {season} observations")
    if horizon < 0:
        raise ValueError("horizon must not be negative")
    return [history[-season + (step % season)] for step in range(horizon)]


def evaluate_csv(
    input_path: Path, train_days: int = 1885, horizon: int = 28
) -> dict[str, int | float | str]:
    if train_days < 7:
        raise ValueError("train_days must be at least 7 for a weekly baseline")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    absolute_error = 0
    squared_error = 0
    forecast_points = 0
    series_count = 0
    target_start = train_days + 1
    target_end = train_days + horizon
    target_columns = [f"d_{day}" for day in range(target_start, target_end + 1)]
    history_columns = [f"d_{day}" for day in range(1, train_days + 1)]

    with input_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{input_path} has no CSV header")
        missing_columns = [
            column
            for column in (*history_columns[-7:], *target_columns)
            if column not in reader.fieldnames
        ]
        if missing_columns:
            raise ValueError(
                f"{input_path} is missing required columns: "
                + ", ".join(missing_columns)
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                history = [int(row[column]) for column in history_columns[-7:]]
                actual = [int(row[column]) for column in target_columns]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid or missing sales value on CSV row {row_number}"
                ) from error

            prediction = seasonal_naive(history, horizon)
            for predicted, observed in zip(prediction, actual):
                error = predicted - observed
                absolute_error += abs(error)
                squared_error += error * error
                forecast_points += 1
            series_count += 1

    if forecast_points == 0:
        raise ValueError(f"{input_path} contains no data rows")

    return {
        "model": "naive_7d",
        "train_end_day": train_days,
        "holdout_start_day": target_start,
        "holdout_end_day": target_end,
        "series_count": series_count,
        "forecast_points": forecast_points,
        "mae": absolute_error / forecast_points,
        "rmse": math.sqrt(squared_error / forecast_points),
        "metric_note": "MAE and RMSE are proxy metrics, not official WRMSSE.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--train-days", type=int, default=1885)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the JSON report.",
    )
    args = parser.parse_args()

    try:
        report = evaluate_csv(args.input, args.train_days, args.horizon)
    except (OSError, ValueError) as error:
        print(f"baseline evaluation failed: {error}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
