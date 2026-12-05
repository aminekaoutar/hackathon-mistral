import tempfile
import unittest
from pathlib import Path

from inventory_desk.forecast_evaluation.baseline import evaluate_csv, seasonal_naive


class SeasonalNaiveTests(unittest.TestCase):
    def test_repeats_last_seven_observations_for_long_horizon(self):
        self.assertEqual(
            seasonal_naive([1, 2, 3, 4, 5, 6, 7], 10),
            [1, 2, 3, 4, 5, 6, 7, 1, 2, 3],
        )

    def test_rejects_insufficient_history(self):
        with self.assertRaises(ValueError):
            seasonal_naive([1, 2], 7)


class CsvEvaluationTests(unittest.TestCase):
    def test_uses_only_training_week_to_predict_holdout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "sales.csv"
            input_path.write_text(
                "item_id,store_id,d_1,d_2,d_3,d_4,d_5,d_6,d_7,d_8,d_9\n"
                "item,store,1,2,3,4,5,6,7,2,4\n",
                encoding="utf-8",
            )

            report = evaluate_csv(input_path, train_days=7, horizon=2)

        self.assertEqual(report["forecast_points"], 2)
        self.assertEqual(report["mae"], 1.5)
        self.assertAlmostEqual(report["rmse"], 2.5**0.5)


if __name__ == "__main__":
    unittest.main()
