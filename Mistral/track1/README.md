# Track 1 forecast evaluation

The holdout protocol is fixed: train through `d_1885`, score the 28 days
`d_1886`–`d_1913`, then forecast `d_1914`–`d_1941`. Do not use the test-window
sales to make a forecast.

## Seasonal-naive baseline

Run from the workspace root:

```bash
python3 Mistral/track1/baseline.py
```

The forecast repeats the final seven training observations for each series.
MAE and RMSE are calculated across all series and holdout points; they are
proxy metrics, not WRMSSE.

## Official M5 WRMSSE

Install the repo dependencies (from the workspace root) and run the weighted score:

```bash
python3 -m pip install -r requirements.txt
python3 -m Mistral.track1.wrmsse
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

## Timestral inference

Install the official Timestral inference package and its CPU-capable PyTorch
dependencies with `python3 -m pip install -r Mistral/track1/requirements.txt`.
The evaluation script defaults to the official 209M model (837 MB); use the
official 5M model for a quick smoke test:

```bash
python3 -m Mistral.track1.timestral_eval \
  --model mistralai/Timestral-5M \
  --mode holdout \
  --item-id HOBBIES_1_001 \
  --store-id CA_1 \
  --output /tmp/timestral-holdout.csv \
  --report /tmp/timestral-holdout.json
```

The script uses only `sales_train_validation.csv`. In holdout mode, Timestral
receives `d_1`–`d_1885` and the script scores its 28-day forecast against
`d_1886`–`d_1913`. In forecast mode it receives `d_1`–`d_1913` and writes
forecasts for `d_1914`–`d_1941` without reading the test answer file:

```bash
python3 -m Mistral.track1.timestral_eval \
  --mode forecast --limit 1 \
  --output /tmp/timestral-forecast.csv
```

Run all 30,490 item-store series by setting `--limit 30490` and choosing an
appropriate `--batch-size`. Score the full holdout output with official WRMSSE:

```bash
python3 -m Mistral.track1.wrmsse \
  --predictions /tmp/timestral-holdout.csv \
  --output /tmp/timestral-wrmsse.json
```

Model weights stay in the local Hugging Face cache and must not be committed.
The Hackathon's ClickHouse SQL integration remains the production path; this
CSV script is for a local inference/backtest and smoke test.

## Publish the final forecast

The holdout comparison favors `naive_7d` on official WRMSSE, so the final
forecast can be generated without Timestral weights. From the repository root,
publish the 28-day `d_1914`–`d_1941` forecast using only `sales_wide` history
through `d_1913`:

```bash
python -m Mistral.track1.forecast_store \
  --env-file /path/to/local/.env \
  --output /tmp/naive7d-forecast.csv
```

The command writes 853,720 forecast rows to `m5.forecasts` and saves a local
CSV copy. Keep that CSV out of Git. The `get_forecast(item_id, store_id)` and
`get_backtest_error(item_id, store_id)` helpers use `get_client(agent=True)` by
default. The latter returns per-series MAE/RMSE and the model-wide holdout
WRMSSE for the Dev 3 tools.
