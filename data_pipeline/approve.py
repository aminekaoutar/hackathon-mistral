"""Rule 5: a human approves or rejects the orders the agents drafted in m5.decisions.

    python data_pipeline/approve.py                            # list the orders waiting for a human
    python data_pipeline/approve.py --run-id <run_id> --approve
    python data_pipeline/approve.py --run-id <run_id> --reject

Runs as the team user (CLICKHOUSE_USER). The agents' user, m5_agent, is refused by ClickHouse:
an agent can draft an order but never approve it.
"""

import argparse
import re
import sys

from ch import get_client

PENDING = """
    SELECT run_id, item_id, store_id, recommended_order, rule, stock_assumed,
           left(reasoning, 90), created_at
    FROM m5.decisions WHERE approved IS NULL ORDER BY created_at DESC
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id")
    verdict = parser.add_mutually_exclusive_group()
    verdict.add_argument("--approve", action="store_true")
    verdict.add_argument("--reject", action="store_true")
    args = parser.parse_args()
    client = get_client()

    if not args.run_id:
        rows = client.query(PENDING).result_rows
        print(f"{len(rows)} order(s) waiting for a human:")
        for run_id, item, store, order, rule, stock, reasoning, created in rows:
            print(f"  {run_id}  {item} {store}: order {order} (rule {rule}, assumed stock {stock:g})  {created}")
            print(f"      {reasoning}...")
        print("Approve one with: python data_pipeline/approve.py --run-id <run_id> --approve")
        return

    if not (args.approve or args.reject):
        sys.exit("Say --approve or --reject.")
    if not re.fullmatch(r"[A-Za-z0-9_.:\-]+", args.run_id):
        sys.exit("Unexpected characters in --run-id.")
    (pending,) = client.query(
        f"SELECT count() FROM m5.decisions WHERE run_id = '{args.run_id}' AND approved IS NULL"
    ).result_rows[0]
    if not pending:
        sys.exit(f"No order waiting for a human with run_id {args.run_id}.")
    verdict = "true" if args.approve else "false"
    client.command(
        f"ALTER TABLE m5.decisions UPDATE approved = {verdict} WHERE run_id = '{args.run_id}' AND approved IS NULL",
        settings={"mutations_sync": 1},  # wait until the update is applied
    )
    print(f"{'Approved' if args.approve else 'Rejected'}: {pending} order(s) with run_id {args.run_id}.")


if __name__ == "__main__":
    main()
