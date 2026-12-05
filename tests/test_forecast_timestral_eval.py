import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from forecast.timestral_eval import evaluate


class FakeForecast:
    def quantile(self, level):
        value = {0.1: 2.0, 0.5: 3.0, 0.9: 4.0}[level]
        return torch.full((1, 1, 28), value)


class FakeForecaster:
    def __init__(self):
        self.context = None

    def forecast(self, context, prediction_length):
        self.context = context.copy()
        if prediction_length != 28:
            raise AssertionError("Expected a 28-day forecast")
        return FakeForecast()


class TimestralEvalTests(unittest.TestCase):
    def _write_sales_csv(self, path):
        columns = [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            *(f"d_{day}" for day in range(1, 1914)),
        ]
        values = ["HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA"]
        values.extend([1] * 1913)
        for day in range(1879, 1886):
            values[4 + day] = day - 1878
        for day in range(1886, 1914):
            values[4 + day] = 5
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerow(values)

    def test_holdout_forecasts_only_pre_holdout_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            sales_path = temp_path / "sales.csv"
            output_path = temp_path / "forecasts.csv"
            self._write_sales_csv(sales_path)
            fake_model = FakeForecaster()

            with patch(
                "forecast.timestral_eval.TimestralForecaster.from_pretrained",
                return_value=fake_model,
            ):
                report = evaluate(
                    sales_path,
                    output_path,
                    None,
                    mode="holdout",
                    item_id="HOBBIES_1_001",
                    store_id="CA_1",
                )

            self.assertEqual(fake_model.context.shape, (1, 1885))
            self.assertEqual(fake_model.context[0, -7:].tolist(), [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(report["holdout_points"], 28)
            self.assertEqual(report["model"], "timestral-209M")
            self.assertEqual(report["mae"], 2.0)
            with output_path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(len(list(reader)), 28)
                self.assertIn("actual", reader.fieldnames)

    def test_final_forecast_file_does_not_contain_actuals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            sales_path = temp_path / "sales.csv"
            output_path = temp_path / "forecasts.csv"
            self._write_sales_csv(sales_path)

            with patch(
                "forecast.timestral_eval.TimestralForecaster.from_pretrained",
                return_value=FakeForecaster(),
            ):
                report = evaluate(
                    sales_path,
                    output_path,
                    None,
                    mode="forecast",
                    item_id="HOBBIES_1_001",
                    store_id="CA_1",
                )

            self.assertEqual(report["train_end_day"], 1913)
            self.assertEqual(report["forecast_start_day"], 1914)
            with output_path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                self.assertNotIn("actual", reader.fieldnames)
                rows = list(reader)
            self.assertEqual(len(rows), 28)


if __name__ == "__main__":
    unittest.main()
