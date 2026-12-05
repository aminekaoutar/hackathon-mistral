"""Shared ClickHouse helpers for the Dev 1 scripts. All tables live in the m5 database.

Test your connection with:  python -m inventory_desk.clickhouse_data.ch
"""

import os
from datetime import date, timedelta
from pathlib import Path

import clickhouse_connect

REPO_DIR = Path(__file__).resolve().parents[2]  # inventory_desk/clickhouse_data/ch.py -> repo root
TRACK_DIR = Path(__file__).resolve().parent  # inventory_desk/clickhouse_data: schema.sql and CLEANING.md


def load_env_file(path: Path = REPO_DIR / ".env") -> None:
    """Read the KEY=VALUE lines of .env into os.environ. Variables already set in the shell win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file()

# The M5 CSV files. Default data/m5/ (shared with inventory_desk/forecast_evaluation); set M5_DATA_DIR to override.
DATA_DIR = Path(os.environ.get("M5_DATA_DIR", REPO_DIR / "data" / "m5"))

FIRST_DAY = date(2011, 1, 29)  # d_1
N_SERIES = 30_490
LAST_TRAIN_D = 1913  # sales_daily holds d_1 to d_1913
TEST_DAYS = range(1914, 1942)  # d_1914 to d_1941, the test window (rule A)


def get_client(agent: bool = False):
    """ClickHouse client. agent=True connects as the agents' user (CLICKHOUSE_AGENT_USER):
    read-only, no access to sales_test (rule A), can add decisions but not approve them (rule 5).
    Every agent tool must use agent=True."""
    prefix = "CLICKHOUSE_AGENT_" if agent else "CLICKHOUSE_"
    return clickhouse_connect.get_client(
        host=os.environ["CLICKHOUSE_HOST"],
        username=os.environ[prefix + "USER"],
        password=os.environ[prefix + "PASSWORD"],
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


if __name__ == "__main__":
    tables = get_client().query(
        "SELECT name, total_rows FROM system.tables WHERE database = 'm5' ORDER BY name"
    ).result_rows
    print(f"Connected to {os.environ['CLICKHOUSE_HOST']} as {os.environ['CLICKHOUSE_USER']}.")
    for name, rows in tables:
        print(f"  m5.{name:<12} {'view' if rows is None else f'{rows:,} rows'}")
    if os.environ.get("CLICKHOUSE_AGENT_USER"):
        agent = get_client(agent=True)
        (sales,) = agent.query("SELECT count() FROM m5.sales_daily").result_rows[0]
        try:
            agent.query("SELECT count() FROM m5.sales_test")
            rule_a = "PROBLEM: it can read sales_test"
        except Exception:
            rule_a = "it cannot read sales_test (rule A)"
        print(f"Agent user {os.environ['CLICKHOUSE_AGENT_USER']}: reads sales_daily ({sales:,} rows), {rule_a}.")
