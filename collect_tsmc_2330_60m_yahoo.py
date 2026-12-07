#!/usr/bin/env python3
"""Fetch free Yahoo Finance 60-minute bars for TSMC and calculate MA60/MA240.

This is a provisional research-data adapter, NOT an official TWSE data feed.
Yahoo Finance intraday history is limited (typically about 730 days), may be
revised, and must not be represented as a full-history or exchange-certified
dataset. No trades or strategy rules are inferred by this collector.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKER = "2330.TW"
TZ = "Asia/Taipei"
COLUMNS = ["open", "high", "low", "close", "volume"]


def download_bars(period: str = "max") -> pd.DataFrame:
    raw = yf.download(
        TICKER,
        period=period,
        interval="60m",
        auto_adjust=False,
        prepost=False,
        actions=False,
        progress=False,
        threads=False,
        group_by="column",
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no 60-minute bars for 2330.TW")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise RuntimeError(f"Yahoo response missing columns: {missing}")

    idx = pd.DatetimeIndex(pd.to_datetime(raw.index))
    if idx.tz is None:
        # Yahoo normally returns an exchange-local timezone-aware index.
        # Naive timestamps are interpreted as Taipei local time, never UTC.
        idx = idx.tz_localize(TZ)
    else:
        idx = idx.tz_convert(TZ)

    df = raw[COLUMNS].copy()
    df.index = idx
    df.index.name = "timestamp"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Keep regular Taiwan cash-session bars only. Yahoo labels intraday bars
    # by their opening timestamp; 13:00 is the final regular 60m bar label.
    minutes = df.index.hour * 60 + df.index.minute
    df = df[(minutes >= 9 * 60) & (minutes <= 13 * 60)].copy()

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df[df["volume"] >= 0]
    if df.empty:
        raise RuntimeError("No valid regular-session bars remain after validation")

    invalid_ohlc = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if invalid_ohlc.any():
        raise RuntimeError(f"Invalid OHLC relationships in {int(invalid_ohlc.sum())} bars")

    # MA60 / MA240 mean 60 / 240 completed 60-minute bars, not minutes.
    df["ma60"] = df["close"].rolling(60, min_periods=60).mean()
    df["ma240"] = df["close"].rolling(240, min_periods=240).mean()
    df["bar_number"] = range(1, len(df) + 1)
    df["ticker"] = TICKER
    df["source"] = "Yahoo Finance chart API (unofficial; auto_adjust=False)"
    df = df.reset_index()
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    df["trading_date"] = df["timestamp"].str.slice(0, 10)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/tsmc_2330_60m")
    parser.add_argument("--period", default="max", help="Yahoo period; max is typically limited to about 730 days")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    bars = download_bars(args.period)
    csv_path = out / "tsmc_2330_60m_yahoo_provisional.csv"
    bars.to_csv(csv_path, index=False, float_format="%.6f")

    counts = bars.groupby("trading_date").size()
    metadata = {
        "ticker": TICKER,
        "interval": "60m",
        "indicator_definition": {
            "ma60": "rolling mean of 60 completed 60-minute close bars",
            "ma240": "rolling mean of 240 completed 60-minute close bars",
        },
        "source": "Yahoo Finance chart API",
        "source_status": "unofficial, non-exchange-certified; not official TWSE data",
        "auto_adjust": False,
        "requested_period": args.period,
        "first_bar": str(bars["timestamp"].iloc[0]),
        "last_bar": str(bars["timestamp"].iloc[-1]),
        "bar_count": int(len(bars)),
        "trading_days": int(counts.size),
        "min_bars_per_day": int(counts.min()),
        "max_bars_per_day": int(counts.max()),
        "days_with_fewer_than_4_bars": int((counts < 4).sum()),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Yahoo intraday history is typically limited to about 730 days.",
            "This dataset cannot validate the full 2018-present history.",
            "Bars may be revised and are not official exchange records.",
            "No entry/exit rules or backtest results are generated by this collector.",
            "Volume units and intraday bar construction follow Yahoo's feed.",
        ],
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
