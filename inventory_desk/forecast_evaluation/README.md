# Track 1 forecast evaluation

The holdout protocol is fixed: train through `d_1885`, score the 28 days
`d_1886`–`d_1913`, then forecast `d_1914`–`d_1941`. Do not use the test-window
sales to make a forecast.

## Seasonal-naive baseline

Run from the repo root. The M5 CSV files are read from `data/m5/`
(`weights_validation.csv` included, from `m5.zip`); set `M5_DATA_DIR` to use another folder.

```bash
python3 -m inventory_desk.forecast_evaluation.baseline
```

The forecast repeats the final seven training observations for each series.
MAE and RMSE are calculated across all series and holdout points; they are
proxy metrics, not WRMSSE.

## Official M5 WRMSSE

Run the weighted score (dependencies: the root requirements.txt):

```bash
python3 -m inventory_desk.forecast_evaluation.wrmsse
```

For each of M5's 12 hierarchy levels, the implementation aggregates unit sales,
computes RMSSE using the mean squared one-day difference in the training window
as its scale, and applies that level's `weights_validation.csv` weights. The
final WRMSSE is the arithmetic mean of the 12 level-weighted RMSSE values.
Formula and competition details: [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/overview/evaluation).

Both scripts accept `--output path.json` to save the printed report.

## Seasonal-naive holdout result

On the provided M5 validation data, the 7-day baseline scores MAE `1.23235`,
RMSE `2.75946`, and WRMSSE `0.97545`. MAE/RMSE are pooled over all 853,720
forecast points; WRMSSE uses all 42,840 weighted series across 12 levels.
