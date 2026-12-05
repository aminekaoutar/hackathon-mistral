"""Tasks 1.3 and 1.4: data checks and cleaning decisions, written to m5.data_checks.

    python -m inventory_desk.clickhouse_data.checks

Each run appends one row per check (status pass, warn or fail) and one row per cleaning
decision (status decision), all with the same run_at, then rewrites inventory_desk/clickhouse_data/CLEANING.md.
Latest run:
    SELECT * FROM m5.data_checks WHERE run_at = (SELECT max(run_at) FROM m5.data_checks)
"""

import sys

from inventory_desk.clickhouse_data.ch import FIRST_DAY, LAST_TRAIN_D, N_SERIES, TEST_DAYS, TRACK_DIR, d_to_date, get_client

N_PRICES = 6_841_121
N_CALENDAR_DAYS = 1_969


def one(client, sql: str) -> tuple:
    return client.query(sql).result_rows[0]


def run_checks(client) -> tuple[list, dict]:
    """Returns the check rows (name, status, detail) and the numbers the decisions quote."""
    rows = []

    def check(name: str, passed: bool, detail: str, otherwise: str = "fail") -> None:
        rows.append((name, "pass" if passed else otherwise, detail))

    n_rows, n_ids, n_pairs = one(client, "SELECT count(), uniqExact(id), uniqExact(item_id, store_id) FROM m5.series")
    check(
        "unique_item_store_ids",
        n_rows == n_ids == n_pairs == N_SERIES,
        f"{n_rows:,} series, {n_ids:,} distinct ids, {n_pairs:,} distinct item-store pairs (expected {N_SERIES:,})",
    )

    sales_rows, calendar_rows, price_rows = one(client, """
        SELECT (SELECT count() FROM m5.sales_daily), (SELECT count() FROM m5.calendar), (SELECT count() FROM m5.prices)
    """)
    check(
        "row_counts",
        (sales_rows, calendar_rows, price_rows) == (N_SERIES * LAST_TRAIN_D, N_CALENDAR_DAYS, N_PRICES),
        f"sales_daily {sales_rows:,} (expected {N_SERIES:,} x {LAST_TRAIN_D:,} = {N_SERIES * LAST_TRAIN_D:,}), "
        f"calendar {calendar_rows:,} (expected {N_CALENDAR_DAYS:,}), prices {price_rows:,} (expected {N_PRICES:,})",
    )

    first_date, last_date = FIRST_DAY, d_to_date(f"d_{LAST_TRAIN_D}")
    incomplete, min_days, max_days, earliest, latest = one(client, f"""
        SELECT countIf(n_rows != {LAST_TRAIN_D} OR n_dates != {LAST_TRAIN_D}
                       OR first != toDate('{first_date}') OR last != toDate('{last_date}')),
               min(n_dates), max(n_dates), min(first), max(last)
        FROM (SELECT item_id, store_id, count() AS n_rows, uniqExact(date) AS n_dates,
                     min(date) AS first, max(date) AS last
              FROM m5.sales_daily GROUP BY item_id, store_id)
    """)
    check(
        "all_days_per_series",
        incomplete == 0,
        f"{incomplete} series without exactly {LAST_TRAIN_D:,} distinct days from {first_date} to {last_date} "
        f"(min {min_days:,}, max {max_days:,} days; all sales from {earliest} to {latest})",
    )

    negative_train, negative_test = one(client, """
        SELECT (SELECT countIf(sales < 0) FROM m5.sales_daily), (SELECT countIf(sales < 0) FROM m5.sales_test)
    """)
    check(
        "no_negative_sales",
        negative_train == negative_test == 0,
        f"{negative_train} negative values in sales_daily, {negative_test} in sales_test",
    )

    (unmatched,) = one(client, """
        SELECT count() FROM (SELECT DISTINCT d, date FROM m5.sales_daily) AS s
        LEFT ANTI JOIN m5.calendar AS c ON s.d = c.d AND s.date = c.date
    """)
    check("every_d_in_calendar", unmatched == 0, f"{unmatched} (d, date) pairs of sales_daily missing from calendar")

    na_text, event_days = one(client, """
        SELECT countIf(event_name_1 = 'NA' OR event_type_1 = 'NA' OR event_name_2 = 'NA' OR event_type_2 = 'NA'),
               countIf(event_name_1 IS NOT NULL)
        FROM m5.calendar
    """)
    check(
        "calendar_no_NA_text",
        na_text == 0,
        f"{event_days} days with an event; {na_text} event cells hold the text 'NA' instead of NULL",
    )

    bad_stored, weeks, not_listed, sold_not_listed = one(client, """
        SELECT (SELECT countIf(sell_price IS NULL OR sell_price <= 0) FROM m5.prices),
               count(), countIf(p.sell_price IS NULL), countIf(p.sell_price IS NULL AND w.units > 0)
        FROM (SELECT s.item_id, s.store_id, c.wm_yr_wk, sum(s.sales) AS units
              FROM m5.sales_daily AS s INNER JOIN m5.calendar AS c ON s.date = c.date
              GROUP BY s.item_id, s.store_id, c.wm_yr_wk) AS w
        LEFT JOIN m5.prices AS p
            ON w.item_id = p.item_id AND w.store_id = p.store_id AND w.wm_yr_wk = p.wm_yr_wk
    """)
    rows.append((
        "null_prices",
        "fail" if bad_stored else ("warn" if not_listed else "pass"),
        f"{bad_stored} NULL or non-positive prices stored; {not_listed:,} of {weeks:,} item-store-weeks of "
        f"sales_daily have no listed price ({not_listed / weeks:.1%}, they read as NULL, never 0); "
        f"{sold_not_listed:,} of those weeks still have sales",
    ))

    late, never_sold, leading_rows, longest = one(client, f"""
        SELECT countIf(first_sale_date > toDate('{FIRST_DAY}')),
               countIf(first_sale_date IS NULL),
               sum(if(first_sale_date IS NULL, {LAST_TRAIN_D}, dateDiff('day', toDate('{FIRST_DAY}'), first_sale_date))),
               max(dateDiff('day', toDate('{FIRST_DAY}'), first_sale_date))
        FROM m5.series
    """)
    rows.append((
        "leading_zero_days",
        "warn" if leading_rows else "pass",
        f"{late:,} of {N_SERIES:,} series start selling after d_1; {leading_rows:,} rows "
        f"({leading_rows / sales_rows:.1%} of sales_daily) are zeros before the first sale; "
        f"{never_sold} series never sell up to d_{LAST_TRAIN_D}; longest wait {longest:,} days. "
        f"Launch date per series: m5.series.first_sale_date",
    ))

    test_rows, test_first, test_last = one(client, "SELECT count(), min(date), max(date) FROM m5.sales_test")
    expected_test = (N_SERIES * len(TEST_DAYS), d_to_date(f"d_{TEST_DAYS[0]}"), d_to_date(f"d_{TEST_DAYS[-1]}"))
    check(
        "test_window_kept_apart",
        latest == last_date and (test_rows, test_first, test_last) == expected_test,
        f"sales_daily ends {latest} (d_{LAST_TRAIN_D}); sales_test holds {test_rows:,} rows from {test_first} "
        f"to {test_last} (d_{TEST_DAYS[0]} to d_{TEST_DAYS[-1]}), only for the final score (rule A)",
    )

    levels, lowest, highest = one(client, """
        SELECT count(), min(total), max(total)
        FROM (SELECT level_id, sum(weight) AS total FROM m5.weights GROUP BY level_id)
    """)
    check(
        "weights_per_level",
        levels == 12 and highest - lowest < 1e-4,
        f"{levels} levels in weights_validation.csv, the weights of each level sum to {lowest:.6f} to {highest:.6f}",
    )

    (zero_share,) = one(client, "SELECT countIf(sales = 0) / count() FROM m5.sales_clean")
    return rows, {"leading_rows": leading_rows, "zero_share": zero_share}


def decisions(numbers: dict) -> list:
    return [
        ("decision_drop_leading_zeros",
         f"Train on m5.sales_clean, which starts each series at its first sale. The {numbers['leading_rows']:,} "
         f"zeros before it stay in sales_daily as raw data, so every series keeps its {LAST_TRAIN_D:,} days, "
         "but no model sees them."),
        ("decision_null_prices_stay_null",
         "prices keeps only the listed weeks, as in sell_prices.csv. A week with no listing reads as NULL "
         "(sell_price is Nullable), never 0."),
        ("decision_keep_intermittent_zeros",
         f"After the first sale, {numbers['zero_share']:.1%} of days still have zero sales. They are kept as they "
         "are, with no imputation: most are slow sellers, some may be stockouts."),
        ("decision_calendar_na_is_null",
         "calendar.csv writes 'no event' as NA. It is stored as NULL, so find events with IS NOT NULL. "
         "The d column, missing from the new calendar.csv, is rebuilt from the date."),
        ("decision_test_window_kept_apart",
         f"Sales of d_{TEST_DAYS[0]} to d_{TEST_DAYS[-1]} are only in m5.sales_test, read only to score the final "
         f"forecast after it is made (rule A). sales_daily stops at d_{LAST_TRAIN_D}."),
        ("decision_weights_validation_only",
         "Only weights_validation.csv is loaded (dollar sales of d_1886 to d_1913). weights_evaluation.csv is "
         "computed from the test-window sales, so it stays out (rule A)."),
    ]


def write_markdown(run_at, check_rows: list, decision_rows: list) -> None:
    lines = [
        "# Data checks and cleaning decisions (Dev 1)",
        "",
        f"Generated by `python -m inventory_desk.clickhouse_data.checks` at {run_at:%Y-%m-%d %H:%M} (ClickHouse server time). "
        "The same rows are in `m5.data_checks`.",
        "",
        "## Cleaning decisions",
        "",
        *[f"- **{name.removeprefix('decision_').replace('_', ' ')}**: {detail}" for name, _, detail in decision_rows],
        "",
        "## Time split",
        "",
        "| Window | Days | Dates | Table |",
        "|---|---|---|---|",
        "| Train | d_1 to d_1885 | 2011-01-29 to 2016-03-27 | `sales_clean` |",
        "| Holdout | d_1886 to d_1913 | 2016-03-28 to 2016-04-24 | `sales_daily` |",
        "| Forecast (test window) | d_1914 to d_1941 | 2016-04-25 to 2016-05-22 | `sales_test`, scoring only |",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
        *[f"| {name} | {status} | {detail} |" for name, status, detail in check_rows],
        "",
    ]
    (TRACK_DIR / "CLEANING.md").write_text("\n".join(lines))


def main() -> None:
    client = get_client()
    (run_at,) = one(client, "SELECT now()")
    check_rows, numbers = run_checks(client)
    decision_rows = [(name, "decision", detail) for name, detail in decisions(numbers)]
    all_rows = [(*row, run_at) for row in check_rows + decision_rows]
    client.insert("m5.data_checks", all_rows, column_names=["check_name", "status", "detail", "run_at"])
    write_markdown(run_at, check_rows, decision_rows)

    for name, status, detail in check_rows:
        print(f"{status.upper():5} {name}: {detail}")
    print(f"\n{len(check_rows)} checks and {len(decision_rows)} decisions written to m5.data_checks "
          f"(run_at {run_at}) and inventory_desk/clickhouse_data/CLEANING.md")
    if any(status == "fail" for _, status, _ in check_rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
