"""Shared ClickHouse helpers for the Dev 1 scripts. All tables live in the m5 database."""

import os
from datetime import date, timedelta
from pathlib import Path

import clickhouse_connect

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
TRACK_DIR = Path(__file__).resolve().parent

FIRST_DAY = date(2011, 1, 29)  # d_1
N_SERIES = 30_490
LAST_TRAIN_D = 1913  # sales_daily holds d_1 to d_1913
TEST_DAYS = range(1914, 1942)  # d_1914 to d_1941, the test window (rule A)


def get_client():
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        username=os.environ["CLICKHOUSE_USER"],
        password=os.environ["CLICKHOUSE_PASSWORD"],
        secure=True,
        send_receive_timeout=900,
    )


def d_to_date(d: str) -> date:
    """'d_1' -> 2011-01-29."""
    return FIRST_DAY + timedelta(days=int(d[2:]) - 1)


def run_sql_file(client, path: Path) -> None:
    """Run every statement of a .sql file. Statements end with ';' (none inside comments)."""
    for statement in path.read_text().split(";"):
        code = "\n".join(
            line for line in statement.splitlines() if not line.strip().startswith("--")
        ).strip()
        if code:
            client.command(code)
