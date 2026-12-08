#!/usr/bin/env python3
"""
gold_live_forecast.py
=====================
Forecasts the gold price a few seconds ahead with Chronos-2, once per second,
and evaluates every forecast live against what actually happened.

Each second the script:
  1. fetches the latest price,
  2. checks which earlier forecasts have now "matured" and scores them,
  3. forecasts the next H seconds (median + 10%/90% quantiles),
  4. redraws a terminal dashboard and appends scored forecasts to a CSV.

Evaluation compares the model against a naive baseline ("price stays where it
is now"). At a horizon of seconds, prices behave almost like a random walk, so
beating that baseline is very hard -- the baseline is what keeps you honest.

Install:   pip install "chronos-forecasting>=2.0" pandas requests
Run:       python gold_live_forecast.py                      # real model, Binance PAXG
Test only: python gold_live_forecast.py --source sim --model mock
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
import requests

QLO, QHI = 0.1, 0.9          # interval used for the coverage check (80% nominal)
QUANTILES = [QLO, 0.5, QHI]


# --------------------------------------------------------------------------
# Price sources. Anything with .history(n) -> {epoch_sec: price} and
# .price() -> float can be plugged in here (e.g. your broker's API).
# --------------------------------------------------------------------------
class BinanceSource:
    """PAXG/USDT on Binance: a gold-backed token that trades 24/7 and tracks
    spot gold closely (but it is NOT exactly XAU/USD)."""

    BASE = "https://api.binance.com"

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.http = requests.Session()

    def history(self, n: int = 1000) -> dict[int, float]:
        r = self.http.get(
            f"{self.BASE}/api/v3/klines",
            params={"symbol": self.symbol, "interval": "1s", "limit": min(n, 1000)},
            timeout=5,
        )
        r.raise_for_status()
        return {int(k[0]) // 1000: float(k[4]) for k in r.json()}  # close price

    def price(self) -> float:
        r = self.http.get(
            f"{self.BASE}/api/v3/ticker/price",
            params={"symbol": self.symbol},
            timeout=3,
        )
        r.raise_for_status()
        return float(r.json()["price"])


class SimSource:
    """Synthetic random walk, only for testing the plumbing offline."""

    def __init__(self, start: float = 2000.0, step_vol: float = 0.25):
        self.rng = np.random.default_rng()
        self.p, self.vol = start, step_vol

    def _step(self) -> float:
        self.p += self.rng.normal(0, self.vol)
        return self.p

    def history(self, n: int = 1000) -> dict[int, float]:
        now = int(time.time())
        return {now - n + i: self._step() for i in range(n)}

    def price(self) -> float:
        return self._step()


# --------------------------------------------------------------------------
# Price history on a regular 1-second grid (gaps are forward-filled)
# --------------------------------------------------------------------------
class PriceBook:
    def __init__(self, keep: int = 6000):
        self.d: dict[int, float] = {}
        self.keep = keep

    def update(self, sec: int, price: float) -> None:
        self.d[sec] = price
        if len(self.d) > self.keep * 1.25:
            for s in sorted(self.d)[: len(self.d) - self.keep]:
                del self.d[s]

    def at(self, sec: int) -> float | None:
        """Last known price at or before `sec` (forward-filled)."""
        for s in range(sec, sec - 600, -1):
            if s in self.d:
                return self.d[s]
        return None

    def window(self, end_sec: int, n: int) -> pd.Series:
        start = max(end_sec - n + 1, min(self.d))
        secs = np.arange(start, end_sec + 1)
        vals = [self.d.get(int(s), np.nan) for s in secs]
        s = pd.Series(vals, index=pd.to_datetime(secs, unit="s"), dtype=float)
        return s.ffill().dropna()


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class MockPipeline:
    """Stand-in with the same predict_df interface, to test without the model."""

    def predict_df(self, df, prediction_length, quantile_levels,
                   id_column, timestamp_column, target, **kw):
        last = float(df[target].iloc[-1])
        sigma = float(df[target].diff().std() or 0.0)
        ts = pd.date_range(df[timestamp_column].iloc[-1] + pd.Timedelta(seconds=1),
                           periods=prediction_length, freq="1s")
        out = pd.DataFrame({id_column: df[id_column].iloc[0],
                            timestamp_column: ts, "predictions": last})
        steps = np.sqrt(np.arange(1, prediction_length + 1))
        for q in quantile_levels:
            out[str(q)] = last + NormalDist().inv_cdf(q) * sigma * steps
        return out


def load_pipeline(args):
    if args.model == "mock":
        return MockPipeline()
    from chronos import Chronos2Pipeline  # imported lazily: needs torch

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model_id} on {device} ...")
    return Chronos2Pipeline.from_pretrained(args.model_id, device_map=device)


def _col(df: pd.DataFrame, q: float) -> np.ndarray:
    for key in (str(q), q):
        if key in df.columns:
            return df[key].to_numpy(dtype=float)
    raise KeyError(f"quantile column {q} not found in {list(df.columns)}")


def forecast(pipeline, series: pd.Series, horizon: int):
    ctx = pd.DataFrame({"id": "gold", "timestamp": series.index, "target": series.values})
    out = pipeline.predict_df(
        ctx,
        prediction_length=horizon,
        quantile_levels=QUANTILES,
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    ).sort_values("timestamp")
    med, lo, hi = _col(out, 0.5), _col(out, QLO), _col(out, QHI)
    return med, np.minimum(lo, med), np.maximum(hi, med)


# --------------------------------------------------------------------------
# Live evaluation
# --------------------------------------------------------------------------
@dataclass
class Forecast:
    origin: int
    base: float
    med: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    done: np.ndarray


class LiveMetrics:
    """Rolling per-horizon scores of the model vs the naive 'no change' baseline."""

    def __init__(self, horizon: int, window: int):
        self.rows = [deque(maxlen=window) for _ in range(horizon)]
        self.total = 0

    def add(self, h: int, base, pred, lo, hi, actual) -> None:
        self.rows[h - 1].append((base, pred, lo, hi, actual))
        self.total += 1

    def summary(self, h: int):
        if not self.rows[h - 1]:
            return None
        base, pred, lo, hi, act = np.array(self.rows[h - 1]).T
        mae_m = float(np.mean(np.abs(pred - act)))
        mae_n = float(np.mean(np.abs(base - act)))
        moved = act != base
        dir_acc = (float(np.mean(np.sign(pred[moved] - base[moved]) == np.sign(act[moved] - base[moved])))
                   if moved.any() else float("nan"))
        return {
            "n": len(act),
            "mae_m": mae_m,
            "mae_n": mae_n,
            "skill": (1 - mae_m / mae_n) if mae_n > 0 else float("nan"),
            "dir": dir_acc,
            "cover": float(np.mean((act >= lo) & (act <= hi))),
        }


def pct(x: float) -> str:
    return "  n/a" if x != x else f"{x * 100:5.1f}"


def render(args, now, price, latest, metrics, recent, t_fetch, t_model, status) -> str:
    L = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now))
    L.append(f"{args.symbol} [{args.source}]  {stamp}   fetch {t_fetch * 1000:4.0f} ms | model {t_model * 1000:4.0f} ms")
    L.append(f"Price now: {price:,.2f}" if price is not None else "Price now: --")
    if status:
        L.append(f"Status: {status}")
    L.append("")
    if latest is not None:
        L.append(f"Latest forecast (made at {time.strftime('%H:%M:%S', time.gmtime(latest.origin))}):")
        L.append("   h   target     median    change    q10 .. q90")
        for h in range(1, len(latest.med) + 1):
            tt = time.strftime("%H:%M:%S", time.gmtime(latest.origin + h))
            L.append(f"  +{h:<2d}  {tt}  {latest.med[h - 1]:9.2f}  {latest.med[h - 1] - latest.base:+7.3f}   "
                     f"{latest.lo[h - 1]:.2f} .. {latest.hi[h - 1]:.2f}")
        L.append("")
    L.append(f"Live evaluation (rolling last {args.window} per horizon, {metrics.total} scored in total)")
    L.append("   h     n   MAE model  MAE naive  skill%   dir%   cov80%")
    for h in range(1, args.horizon + 1):
        s = metrics.summary(h)
        if s:
            L.append(f"  +{h:<2d} {s['n']:5d}   {s['mae_m']:9.4f}  {s['mae_n']:9.4f}  {pct(s['skill'])}  "
                     f"{pct(s['dir'])}   {pct(s['cover'])}")
        else:
            L.append(f"  +{h:<2d}     0   (waiting for first forecasts to mature)")
    L.append("")
    L.append("skill% > 0  => better than 'price stays the same'.  dir% ~ 50 => no directional edge.")
    L.append("cov80% should hover near 80 if the uncertainty bands are well calibrated.")
    if recent:
        L.append("")
        L.append("Last scored forecasts:")
        L.extend(f"  {r}" for r in recent)
    return "\n".join(L)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["binance", "sim"], default="binance")
    ap.add_argument("--symbol", default="PAXGUSDT", help="Binance symbol (gold-backed token)")
    ap.add_argument("--model", choices=["chronos", "mock"], default="chronos")
    ap.add_argument("--model-id", default="amazon/chronos-2")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--horizon", type=int, default=10, help="seconds ahead to forecast")
    ap.add_argument("--context", type=int, default=512, help="seconds of history given to the model")
    ap.add_argument("--min-context", type=int, default=60)
    ap.add_argument("--window", type=int, default=600, help="rolling window for live metrics")
    ap.add_argument("--log", default="gold_forecast_log.csv")
    args = ap.parse_args()

    src = BinanceSource(args.symbol) if args.source == "binance" else SimSource()
    if args.source == "sim":
        args.symbol = "SIM"

    book = PriceBook()
    try:
        for s, p in src.history(max(args.context, 600)).items():
            book.update(s, p)
        print(f"Bootstrapped {len(book.d)} seconds of history.")
    except Exception as e:  # not fatal: we just warm up live
        print(f"Could not bootstrap history ({e}); warming up live for {args.min_context}s.")

    pipeline = load_pipeline(args)

    new_file = not os.path.exists(args.log)
    log_f = open(args.log, "a", newline="")
    log = csv.writer(log_f)
    if new_file:
        log.writerow(["origin_utc", "horizon_s", "target_utc", "base_price", "pred_median",
                      "pred_q10", "pred_q90", "actual", "err_model", "err_naive"])

    metrics = LiveMetrics(args.horizon, args.window)
    pending: list[Forecast] = []
    recent: deque[str] = deque(maxlen=5)
    latest: Forecast | None = None
    price = None
    t_model = 0.0
    tty = sys.stdout.isatty()
    next_tick = math.floor(time.time()) + 1

    try:
        while True:
            time.sleep(max(0.0, next_tick - time.time()))
            now = int(time.time())
            status = ""

            # 1) fetch the newest price
            t0 = time.perf_counter()
            try:
                price = src.price()
                book.update(now, price)
                fetched = True
            except Exception as e:
                fetched, status = False, f"data error: {type(e).__name__}"
            t_fetch = time.perf_counter() - t0

            # 2) score forecasts whose target second has arrived
            for f in pending:
                for h in range(1, args.horizon + 1):
                    if f.done[h - 1] or f.origin + h > now:
                        continue
                    actual = book.at(f.origin + h)
                    if actual is None:
                        continue
                    f.done[h - 1] = True
                    m = float(f.med[h - 1])
                    metrics.add(h, f.base, m, f.lo[h - 1], f.hi[h - 1], actual)
                    log.writerow([
                        pd.Timestamp(f.origin, unit="s").isoformat(), h,
                        pd.Timestamp(f.origin + h, unit="s").isoformat(),
                        f"{f.base:.4f}", f"{m:.4f}", f"{f.lo[h - 1]:.4f}", f"{f.hi[h - 1]:.4f}",
                        f"{actual:.4f}", f"{m - actual:+.4f}", f"{f.base - actual:+.4f}",
                    ])
                    if h == args.horizon:
                        recent.append(f"+{h}s: predicted {m:.2f} | actual {actual:.2f} | "
                                      f"model err {m - actual:+.3f} | naive err {f.base - actual:+.3f}")
            pending = [f for f in pending if not f.done.all()]
            log_f.flush()

            # 3) forecast the next `horizon` seconds
            t_model = 0.0
            if fetched:
                series = book.window(now, args.context)
                if len(series) >= args.min_context:
                    try:
                        t1 = time.perf_counter()
                        med, lo, hi = forecast(pipeline, series, args.horizon)
                        t_model = time.perf_counter() - t1
                        latest = Forecast(now, float(series.iloc[-1]), med, lo, hi,
                                          np.zeros(args.horizon, dtype=bool))
                        pending.append(latest)
                        if t_model > 0.9:
                            status = "model is slower than 1 s -> some seconds get skipped"
                    except Exception as e:
                        status = f"forecast error: {type(e).__name__}: {e}"
                else:
                    status = f"warming up ({len(series)}/{args.min_context} s of context)"

            # 4) draw
            text = render(args, now, price, latest, metrics, recent, t_fetch, t_model, status)
            print(("\033[H\033[J" if tty else "\n" + "=" * 70 + "\n") + text, flush=True)

            next_tick = math.floor(time.time()) + 1  # never try to "catch up"
    except KeyboardInterrupt:
        print("\nStopped. Scored forecasts are in", args.log)
    finally:
        log_f.close()


if __name__ == "__main__":
    main()
