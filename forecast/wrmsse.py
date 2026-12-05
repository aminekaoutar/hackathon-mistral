#!/usr/bin/env python3
"""Score the M5 seasonal-naive baseline or supplied forecasts with WRMSSE."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


# M5 CSV files: M5_DATA_DIR if set, else data/m5/, else data/ (same rule as data/ch.py).
_DATA = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = Path(os.environ["M5_DATA_DIR"]) if os.environ.get("M5_DATA_DIR") else next(
    (d for d in (_DATA / "m5", _DATA) if (d / "sales_train_validation.csv").exists()), _DATA / "m5"
)
DEFAULT_SALES = DATA_DIR / "sales_train_validation.csv"
DEFAULT_WEIGHTS = DATA_DIR / "weights_validation.csv"
LEVEL_COUNT = 12


def _read_weights(
    weights_path: Path,
) -> tuple[list[str], dict[str, dict[tuple[str, str], float]]]:
    weights: dict[str, dict[tuple[str, str], float]] = {}
    with weights_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"Level_id", "Agg_Level_1", "Agg_Level_2", "weight"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{weights_path} is missing required weight columns")
        for row in reader:
            level = row["Level_id"]
            key = (row["Agg_Level_1"], row["Agg_Level_2"])
            if key in weights.setdefault(level, {}):
                raise ValueError(f"Duplicate weight key in {level}: {key}")
            weights[level][key] = float(row["weight"])

    levels = sorted(weights, key=lambda value: int(value.removeprefix("Level")))
    if len(levels) != LEVEL_COUNT:
        raise ValueError(f"Expected {LEVEL_COUNT} M5 levels, found {len(levels)}")
    for level in levels:
        total_weight = sum(weights[level].values())
        if not np.isclose(total_weight, 1.0, atol=1e-5):
            raise ValueError(f"Weights for {level} sum to {total_weight}, not 1")
    return levels, weights


def _series_groups(
    item_id: str, department: str, category: str, store_id: str, state_id: str
) -> tuple[tuple[str, str], ...]:
    return (
        ("Total", "X"),
        (state_id, "X"),
        (store_id, "X"),
        (category, "X"),
        (department, "X"),
        (state_id, category),
        (state_id, department),
        (store_id, category),
        (store_id, department),
        (item_id, "X"),
        (state_id, item_id),
        (item_id, store_id),
    )


def _aggregate(
    sales: np.ndarray, group_ids: np.ndarray, group_count: int
) -> np.ndarray:
    dtype = np.result_type(sales.dtype, np.int32)
    aggregated = np.zeros((group_count, sales.shape[1]), dtype=dtype)
    np.add.at(aggregated, group_ids, sales)
    return aggregated


def _read_predictions(
    predictions_path: Path,
    weights: dict[tuple[str, str], float],
    start_day: int,
    horizon: int,
) -> tuple[np.ndarray, str]:
    series_index = {key: index for index, key in enumerate(weights)}
    predictions = np.full((len(series_index), horizon), np.nan, dtype=np.float64)
    model_names: set[str] = set()
    with predictions_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"item_id", "store_id", "d", "model", "median"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{predictions_path} must contain item_id, store_id, d, model, median"
            )
        for row_number, row in enumerate(reader, start=2):
            key = (row["item_id"], row["store_id"])
            if key not in series_index:
                raise ValueError(
                    f"Prediction row {row_number} has unknown item-store key: {key}"
                )
            try:
                day = int(row["d"])
                value = float(row["median"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid day or median on prediction row {row_number}"
                ) from error
            if day < start_day or day >= start_day + horizon:
                raise ValueError(
                    f"Prediction day {day} is outside the expected window "
                    f"{start_day}-{start_day + horizon - 1}"
                )
            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite median on prediction row {row_number}"
                )
            index = series_index[key]
            offset = day - start_day
            if not np.isnan(predictions[index, offset]):
                raise ValueError(
                    f"Duplicate prediction for {key} on d_{day}"
                )
            predictions[index, offset] = value
            model_names.add(row["model"])

    if len(model_names) != 1:
        raise ValueError(
            f"Predictions must use exactly one model name; found {sorted(model_names)}"
        )
    missing_count = int(np.isnan(predictions).sum())
    if missing_count:
        raise ValueError(
            f"{predictions_path} is missing {missing_count} item-store-day predictions"
        )
    return predictions, next(iter(model_names))


def _rmsse_scale(training_sales: np.ndarray) -> np.ndarray:
    if training_sales.shape[1] < 2:
        raise ValueError("At least two training days are required for WRMSSE")
    scale_sum = np.zeros(training_sales.shape[0], dtype=np.float64)
    block_size = 128
    for start in range(0, training_sales.shape[1] - 1, block_size):
        end = min(start + block_size, training_sales.shape[1] - 1)
        differences = training_sales[:, start + 1 : end + 1].astype(np.float64)
        differences -= training_sales[:, start:end]
        scale_sum += np.einsum("ij,ij->i", differences, differences)
    return scale_sum / (training_sales.shape[1] - 1)


def evaluate_wrmsse(
    sales_path: Path = DEFAULT_SALES,
    weights_path: Path = DEFAULT_WEIGHTS,
    train_days: int = 1885,
    horizon: int = 28,
    predictions_path: Path | None = None,
) -> dict[str, Any]:
    if train_days < 7:
        raise ValueError("train_days must be at least 7 for a weekly baseline")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    levels, weights_by_level = _read_weights(weights_path)
    bottom_level = "Level12"
    expected_series = len(weights_by_level[bottom_level])
    required_days = train_days + horizon
    bottom_sales = np.empty((expected_series, required_days), dtype=np.int32)
    predictions = None
    prediction_model = "naive_7d"
    if predictions_path is not None:
        predictions, prediction_model = _read_predictions(
            predictions_path,
            weights_by_level[bottom_level],
            train_days + 1,
            horizon,
        )
    group_ids_by_level = {
        level: np.empty(expected_series, dtype=np.int32) for level in levels
    }
    key_to_index = {
        level: {key: index for index, key in enumerate(weights_by_level[level])}
        for level in levels
    }

    with sales_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{sales_path} has no CSV header")
        required_columns = [
            f"d_{day}" for day in range(1, required_days + 1)
        ]
        missing = [column for column in required_columns if column not in header]
        if missing:
            raise ValueError(
                f"{sales_path} is missing required columns: {', '.join(missing)}"
            )
        day_offset = {column: index for index, column in enumerate(header)}
        day_indices = [day_offset[column] for column in required_columns]

        series_index = 0
        seen_bottom_keys: set[tuple[str, str]] = set()
        for row_number, row in enumerate(reader, start=2):
            if len(row) < 5:
                raise ValueError(f"Malformed sales row {row_number}")
            item_id, department, category, store_id, state_id = row[:5]
            keys = _series_groups(item_id, department, category, store_id, state_id)
            for level, key in zip(levels, keys):
                try:
                    group_ids_by_level[level][series_index] = key_to_index[level][key]
                except KeyError as error:
                    raise ValueError(
                        f"Sales row {row_number} has no matching {level} weight: {key}"
                    ) from error

            bottom_key = (item_id, store_id)
            if bottom_key in seen_bottom_keys:
                raise ValueError(f"Duplicate item-store series: {bottom_key}")
            seen_bottom_keys.add(bottom_key)

            try:
                bottom_sales[series_index] = np.fromiter(
                    (int(row[index]) for index in day_indices),
                    dtype=np.int32,
                    count=required_days,
                )
            except (IndexError, ValueError) as error:
                raise ValueError(f"Invalid sales data on CSV row {row_number}") from error
            series_index += 1
            if series_index > expected_series:
                raise ValueError(
                    f"Found more than {expected_series} bottom-level series"
                )

    if series_index != expected_series:
        raise ValueError(
            f"Expected {expected_series} bottom-level series, found {series_index}"
        )

    train = bottom_sales[:, :train_days]
    actual = bottom_sales[:, train_days : train_days + horizon]
    level_scores: dict[str, float] = {}

    for level in levels:
        level_weights = np.fromiter(
            weights_by_level[level].values(), dtype=np.float64
        )
        aggregated_train = _aggregate(
            train, group_ids_by_level[level], len(level_weights)
        )
        aggregated_actual = _aggregate(
            actual, group_ids_by_level[level], len(level_weights)
        )
        if predictions is None:
            baseline = aggregated_train[:, -7:]
            forecast = baseline[:, np.arange(horizon) % 7]
        else:
            aggregated_predictions = _aggregate(
                predictions[group_ids_by_level[level]],
                group_ids_by_level[level],
                len(level_weights),
            )
            forecast = aggregated_predictions

        scale = _rmsse_scale(aggregated_train)
        rmse = np.sqrt(
            np.mean(
                (aggregated_actual.astype(np.float64) - forecast) ** 2,
                axis=1,
            )
        )
        zero_scale_error = (scale == 0) & (rmse > 0) & (level_weights > 0)
        if np.any(zero_scale_error):
            count = int(np.count_nonzero(zero_scale_error))
            raise ValueError(
                f"{level} has {count} positively weighted series with zero "
                "training scale and non-zero holdout error"
            )
        rmsse = np.divide(
            rmse,
            np.sqrt(scale),
            out=np.zeros_like(rmse),
            where=scale > 0,
        )
        level_scores[level] = float(np.dot(level_weights, rmsse))

    return {
        "model": prediction_model,
        "train_end_day": train_days,
        "holdout_start_day": train_days + 1,
        "holdout_end_day": train_days + horizon,
        "series_count": expected_series,
        "wrmsse": sum(level_scores.values()) / LEVEL_COUNT,
        "level_weighted_rmsse": level_scores,
        "formula": (
            "WRMSSE = mean across 12 levels of the level-weighted RMSSE; "
            "RMSSE = sqrt(mean squared holdout error / mean squared "
            "one-day training difference)."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, default=DEFAULT_SALES)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--train-days", type=int, default=1885)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Long CSV of complete forecast medians from one model.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        report = evaluate_wrmsse(
            args.sales,
            args.weights,
            args.train_days,
            args.horizon,
            args.predictions,
        )
    except (OSError, ValueError) as error:
        print(f"WRMSSE evaluation failed: {error}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
