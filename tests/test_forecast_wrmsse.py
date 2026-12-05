import csv
import math
import tempfile
import unittest
from pathlib import Path

from forecast.wrmsse import evaluate_wrmsse


class WrmsseTests(unittest.TestCase):
    def test_scores_all_twelve_levels_using_training_scale(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            weights_path = temp_path / "weights.csv"
            sales_path = temp_path / "sales.csv"
            levels = [
                ("Level1", "Total", "X"),
                ("Level2", "CA", "X"),
                ("Level3", "CA_1", "X"),
                ("Level4", "FOODS", "X"),
                ("Level5", "FOODS_1", "X"),
                ("Level6", "CA", "FOODS"),
                ("Level7", "CA", "FOODS_1"),
                ("Level8", "CA_1", "FOODS"),
                ("Level9", "CA_1", "FOODS_1"),
                ("Level10", "FOODS_1_001", "X"),
                ("Level11", "CA", "FOODS_1_001"),
                ("Level12", "FOODS_1_001", "CA_1"),
            ]
            with weights_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    ["Level_id", "Agg_Level_1", "Agg_Level_2", "weight"]
                )
                for level in levels:
                    writer.writerow([*level, 1.0])

            with sales_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "item_id",
                        "dept_id",
                        "cat_id",
                        "store_id",
                        "state_id",
                        *(f"d_{day}" for day in range(1, 10)),
                    ]
                )
                writer.writerow(
                    ["FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA", *range(1, 8), 2, 4]
                )

            report = evaluate_wrmsse(
                sales_path, weights_path, train_days=7, horizon=2
            )

        self.assertAlmostEqual(report["wrmsse"], math.sqrt(2.5))
        self.assertEqual(len(report["level_weighted_rmsse"]), 12)

    def test_scores_supplied_forecast_medians_not_the_baseline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            weights_path = temp_path / "weights.csv"
            sales_path = temp_path / "sales.csv"
            predictions_path = temp_path / "predictions.csv"
            levels = [
                ("Level1", "Total", "X"),
                ("Level2", "CA", "X"),
                ("Level3", "CA_1", "X"),
                ("Level4", "FOODS", "X"),
                ("Level5", "FOODS_1", "X"),
                ("Level6", "CA", "FOODS"),
                ("Level7", "CA", "FOODS_1"),
                ("Level8", "CA_1", "FOODS"),
                ("Level9", "CA_1", "FOODS_1"),
                ("Level10", "FOODS_1_001", "X"),
                ("Level11", "CA", "FOODS_1_001"),
                ("Level12", "FOODS_1_001", "CA_1"),
            ]
            with weights_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    ["Level_id", "Agg_Level_1", "Agg_Level_2", "weight"]
                )
                for level in levels:
                    writer.writerow([*level, 1.0])

            with sales_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "item_id",
                        "dept_id",
                        "cat_id",
                        "store_id",
                        "state_id",
                        *(f"d_{day}" for day in range(1, 10)),
                    ]
                )
                writer.writerow(
                    ["FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA", *range(1, 8), 2, 4]
                )

            with predictions_path.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["item_id", "store_id", "d", "model", "median"])
                writer.writerow(["FOODS_1_001", "CA_1", 8, "timestral-5M", 1])
                writer.writerow(["FOODS_1_001", "CA_1", 9, "timestral-5M", 3])

            report = evaluate_wrmsse(
                sales_path,
                weights_path,
                train_days=7,
                horizon=2,
                predictions_path=predictions_path,
            )

        self.assertEqual(report["model"], "timestral-5M")
        self.assertAlmostEqual(report["wrmsse"], 1.0)


if __name__ == "__main__":
    unittest.main()
