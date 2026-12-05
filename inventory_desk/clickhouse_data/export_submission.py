"""Task 1.5: write submission.csv (id, F1..F28) from the forecast medians in m5.forecasts.

    python -m inventory_desk.clickhouse_data.export_submission --model timestral-209M
    python -m inventory_desk.clickhouse_data.export_submission --dummy     # test the export before Dev 2's forecasts exist

The layout is the one of the old M5 sample_submission.csv: 60,980 rows and 29 columns.
The 30,490 *_validation rows hold F1..F28 = d_1914..d_1941, in the row order of
sales_train_validation.csv (m5.series.row_num). The 30,490 *_evaluation rows (d_1942..d_1969)
are outside our forecast window and are set to 0. The ids and the header are compared with
data/m5/sample_submission.csv (or --sample path) and the export stops if they differ.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_desk.clickhouse_data.ch import DATA_DIR, LAST_TRAIN_D, N_SERIES, REPO_DIR, TEST_DAYS, d_to_date, get_client

HORIZON = len(TEST_DAYS)
F_COLUMNS = [f"F{h}" for h in range(1, HORIZON + 1)]


def forecast_medians(client, model: str) -> pd.DataFrame:
    """Latest median per item, store and day of the forecast window: columns item_id, store_id, h, median."""
    return client.query_df(
        f"""
        SELECT item_id, store_id, toUInt16OrZero(substring(d, 3)) - {LAST_TRAIN_D} AS h,
               argMax(median, created_at) AS median
        FROM m5.forecasts
        WHERE model = {{model:String}}
          AND toUInt16OrZero(substring(d, 3)) BETWEEN {TEST_DAYS[0]} AND {TEST_DAYS[-1]}
        GROUP BY item_id, store_id, h
        """,
        parameters={"model": model},
    )


def dummy_medians(client) -> pd.DataFrame:
    """Stand-in to test the export: each series' mean of its last 28 days, repeated for F1..F28."""
    return client.query_df(f"""
        SELECT item_id, store_id, h, mean_sales AS median
        FROM (SELECT item_id, store_id, avg(sales) AS mean_sales
              FROM m5.sales_daily
              WHERE date >= toDate('{d_to_date(f"d_{LAST_TRAIN_D - HORIZON + 1}")}')
              GROUP BY item_id, store_id)
        ARRAY JOIN range(1, {HORIZON + 1}) AS h
    """)


def build_submission(client, medians: pd.DataFrame) -> pd.DataFrame:
    if medians.empty:
        sys.exit("No medians found for d_1914..d_1941. Check the model name in m5.forecasts.")
    series = client.query_df("SELECT id, item_id, store_id FROM m5.series ORDER BY row_num")
    wide = medians.pivot(index=["item_id", "store_id"], columns="h", values="median")
    wide = wide.reindex(columns=range(1, HORIZON + 1))
    wide.columns = F_COLUMNS
    validation = series.merge(wide, left_on=["item_id", "store_id"], right_index=True, how="left")
    incomplete = validation[F_COLUMNS].isna().any(axis=1)
    if incomplete.any():
        examples = ", ".join(validation.loc[incomplete, "id"].head(3))
        sys.exit(f"{incomplete.sum():,} of {N_SERIES:,} series lack a median for some of the 28 days, e.g. {examples}")
    validation = validation[["id", *F_COLUMNS]]
    evaluation = validation.assign(id=validation["id"].str.replace(r"_validation$", "_evaluation", regex=True))
    evaluation[F_COLUMNS] = 0.0
    return pd.concat([validation, evaluation], ignore_index=True)


def validate(submission: pd.DataFrame, sample_path: Path | None) -> None:
    problems = []
    if submission.shape != (2 * N_SERIES, HORIZON + 1):
        problems.append(f"shape {submission.shape}, expected ({2 * N_SERIES}, {HORIZON + 1})")
    if submission["id"].duplicated().any():
        problems.append(f"{submission['id'].duplicated().sum()} duplicated ids")
    if not np.isfinite(submission[F_COLUMNS].to_numpy()).all():
        problems.append("non-finite values")
    if sample_path:
        sample = pd.read_csv(sample_path)
        if list(sample.columns) != list(submission.columns):
            problems.append(f"header differs from the sample: {list(sample.columns)[:3]}...")
        if sample["id"].tolist() != submission["id"].tolist():
            problems.append("ids or their order differ from the sample")
    if problems:
        sys.exit("Submission is not valid: " + "; ".join(problems))
    negatives = int((submission[F_COLUMNS] < 0).to_numpy().sum())
    if negatives:
        print(f"Warning: {negatives:,} negative medians, kept as they are")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="model name in m5.forecasts, for example timestral-209M")
    source.add_argument("--dummy", action="store_true", help="use a stand-in median to test the export")
    parser.add_argument("--sample", type=Path, default=DATA_DIR / "sample_submission.csv",
                        help="old sample_submission.csv, to compare ids and header (default: data/m5/)")
    parser.add_argument("--out", type=Path, default=REPO_DIR / "submission.csv")
    args = parser.parse_args()

    client = get_client()
    medians = dummy_medians(client) if args.dummy else forecast_medians(client, args.model)
    submission = build_submission(client, medians)
    sample = args.sample if args.sample.exists() else None
    validate(submission, sample)
    submission.to_csv(args.out, index=False)
    label = "dummy medians (last-28-day mean)" if args.dummy else f"model {args.model}"
    print(f"Wrote {args.out}: {len(submission):,} rows x {submission.shape[1]} columns from {label}")
    if sample:
        print(f"Ids, their order and the header match {sample} exactly.")
    else:
        print(f"Ids not compared: {args.sample} not found.")


if __name__ == "__main__":
    main()
