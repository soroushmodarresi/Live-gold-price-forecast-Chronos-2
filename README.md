# Live gold price forecasting with Chronos-2

Forecasts the gold price a few seconds ahead once per second using
[Chronos-2](https://huggingface.co/amazon/chronos-2), then scores every forecast
live against a naive "price stays the same" baseline.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
# real model + live data (Binance PAXG/USDT, a gold-backed token)
python gold_live_forecast.py

# offline test with a synthetic price and a mock model
python gold_live_forecast.py --source sim --model mock
```

Useful options: `--horizon 10`, `--context 512`, `--device cpu|cuda|mps`,
`--model-id amazon/chronos-2`.

## What you see

- Latest forecast: median plus 10%/90% band for each of the next seconds
- Live evaluation per horizon: MAE of the model vs. the naive baseline,
  skill % (positive = better than baseline), directional accuracy, and
  coverage of the 80% interval
- Every scored forecast is appended to `gold_forecast_log.csv`

## Notes

- Second-level prices behave almost like a random walk, so beating the naive
  baseline is hard. Skill near zero is normal.
- PAXG tracks spot gold closely but is not exactly XAU/USD. Swap in another
  data source by implementing `history(n)` and `price()`.
- Educational project. Not financial advice.
