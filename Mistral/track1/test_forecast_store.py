import unittest
from datetime import datetime

from forecast_store import get_backtest_error, get_forecast


class FakeResult:
    def __init__(self, rows):
        self.result_rows = rows


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    def query(self, *_args, **_kwargs):
        return FakeResult(next(self.responses))


class ForecastStoreTests(unittest.TestCase):
    def test_returns_latest_complete_forecast(self):
        rows = [("d_1914", 1, 2, 3)] + [
            (f"d_{day}", 1, 2, 3) for day in range(1915, 1942)
        ]
        result = get_forecast("item", "store", client=FakeClient([rows]))
        self.assertEqual(len(result), 28)
        self.assertEqual(result[0], {"d": "d_1914", "q10": 1, "median": 2, "q90": 3})

    def test_rejects_incomplete_latest_forecast(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            get_forecast(
                "item", "store",
                client=FakeClient([[("d_1914", 1, 2, 3)]]),
            )

    def test_returns_latest_backtest_record(self):
        timestamp = datetime(2026, 12, 5, 12, 0)
        result = get_backtest_error(
            "item", "store",
            client=FakeClient([
                [(1.0, 2.0, "per-series holdout", timestamp)],
                [(0.9,)],
            ]),
        )
        self.assertEqual(result["wrmsse"], 0.9)
        self.assertEqual(result["mae"], 1.0)
        self.assertEqual(result["note"], "per-series holdout")


if __name__ == "__main__":
    unittest.main()
