"""Download Alpaca crypto historical bars and prepare CSV datasets.

The class in this module is intentionally narrower than ``TradingBot``: it only
fetches market data, normalizes the returned bars, and writes reviewable CSV
files. It reuses ``TradingBotConfig`` defaults where they make sense, while
avoiding the trading, streaming, and analytics side effects of constructing the
full bot.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta as ta
from alpaca.data.historical.crypto import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

from alpaca_crypto_bot.trading_bot import TradingBotConfig


@dataclass(frozen=True)
class HistoricalCsvResult:
    """Result metadata for a generated historical-data CSV."""

    dataframe: pd.DataFrame
    csv_path: Path


class HistoricalBarsCSVGenerator:
    """Download, normalize, enrich, and save historical crypto bars.

    ``TradingBot.get_historical_bars`` performs the same Alpaca request and
    index normalization for live bot startup. This class keeps that behavior
    focused on offline data generation and CSV output, without initializing
    trading clients, streams, or Parquet analytics sinks.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        config: Optional[TradingBotConfig] = None,
        output_dir: str | os.PathLike[str] | None = None,
        hist_client: CryptoHistoricalDataClient | None = None,
    ) -> None:
        """Create a historical bars CSV generator.

        Parameters
        ----------
        api_key, api_secret:
            Alpaca credentials. If omitted, reads ``ALPACA_API_KEY`` and
            ``ALPACA_SECRET_KEY`` from the environment.
        config:
            Optional live-bot config. Symbol, timeframe, timezone, indicator
            periods, and data API URL are reused from it.
        output_dir:
            Directory for both normalized and indicator CSVs. Defaults to
            ``<config.logs_dir>/historical_data``.
        hist_client:
            Optional prebuilt historical client, useful for tests.
        """
        self.cfg = config or TradingBotConfig()
        self.output_dir = Path(output_dir or Path(self.cfg.logs_dir) / "historical_data")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.api_secret = api_secret or os.getenv("ALPACA_SECRET_KEY")
        self.hist_client = hist_client or self._build_hist_client()

        self.last_historical_csv_path: Path | None = None
        self.last_indicator_csv_path: Path | None = None

    def _build_hist_client(self) -> CryptoHistoricalDataClient:
        """Build the Alpaca historical data client."""
        if not self.api_key:
            raise ValueError("Missing Alpaca API key. Provide api_key or set ALPACA_API_KEY.")
        if not self.api_secret:
            raise ValueError("Missing Alpaca API secret. Provide api_secret or set ALPACA_SECRET_KEY.")
        return CryptoHistoricalDataClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            url_override=self.cfg.data_api_url,
        )

    def download_historical_bars(
        self,
        symbol: str | None = None,
        timeframe: TimeFrame | None = None,
        days_back: int | None = None,
        output_name: str | None = None,
    ) -> HistoricalCsvResult:
        """Download bars from Alpaca, normalize them, and save a CSV.

        Returns the normalized DataFrame and the path of the CSV written under
        ``logs/historical_data`` by default.
        """
        symbol = symbol or self.cfg.symbol
        timeframe = timeframe or self.cfg.history_timeframe
        days_back = self.cfg.history_days_back if days_back is None else days_back

        now = datetime.now(ZoneInfo(self.cfg.timezone))
        req = CryptoBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=timeframe,
            start=now - timedelta(days=days_back),
        )
        bars = self.hist_client.get_crypto_bars(req)
        df = self.normalize_bars(bars.df, symbol=symbol)

        csv_path = self._save_csv(
            df,
            output_name
            or self._default_filename(
                prefix="historical_bars",
                symbol=symbol,
                timeframe=timeframe,
                days_back=days_back,
            ),
        )
        self.last_historical_csv_path = csv_path
        return HistoricalCsvResult(dataframe=df, csv_path=csv_path)

    @staticmethod
    def normalize_bars(df: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
        """Normalize Alpaca bars to a timestamp-indexed, sorted DataFrame."""
        normalized = df.copy()

        if isinstance(normalized.index, pd.MultiIndex):
            normalized = normalized.reset_index()
            timestamp_col = "timestamp"
            if timestamp_col not in normalized.columns:
                timestamp_col = HistoricalBarsCSVGenerator._find_datetime_column(normalized)
            normalized[timestamp_col] = pd.to_datetime(normalized[timestamp_col], utc=True)
            normalized = normalized.set_index(timestamp_col)
        elif "timestamp" in normalized.columns:
            normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
            normalized = normalized.set_index("timestamp")
        else:
            normalized.index = pd.to_datetime(normalized.index, utc=True)

        normalized.index.name = "timestamp"
        normalized = normalized.sort_index()
        if symbol and "symbol" not in normalized.columns:
            normalized["symbol"] = symbol
        return normalized

    def add_indicators(
        self,
        df: pd.DataFrame,
        sma_periods: list[int] | None = None,
        atr_period: int | None = None,
        rsi_period: int | None = None,
        output_name: str | None = None,
    ) -> HistoricalCsvResult:
        """Add pandas-ta SMA/ATR/RSI indicators and save a new CSV."""
        enriched = df.copy()
        self._require_ohlc(enriched)

        for col in ["open", "high", "low", "close", "volume"]:
            if col in enriched.columns:
                enriched[col] = pd.to_numeric(enriched[col], errors="coerce")

        sma_periods = sma_periods or self.cfg.sma_periods
        atr_period = atr_period or self.cfg.atr_period
        rsi_period = rsi_period or self.cfg.rsi_period

        for period in sma_periods:
            enriched[f"SMA_{period}"] = ta.sma(enriched["close"], length=period)
        enriched["ATR"] = ta.atr(
            high=enriched["high"],
            low=enriched["low"],
            close=enriched["close"],
            length=atr_period,
        )
        enriched["RSI"] = ta.rsi(enriched["close"], length=rsi_period)

        symbol = self._symbol_from_frame(enriched) or self.cfg.symbol
        csv_path = self._save_csv(
            enriched,
            output_name
            or self._default_filename(
                prefix="historical_bars_with_indicators",
                symbol=symbol,
                timeframe=self.cfg.history_timeframe,
                days_back=self.cfg.history_days_back,
            ),
        )
        self.last_indicator_csv_path = csv_path
        return HistoricalCsvResult(dataframe=enriched, csv_path=csv_path)

    def download_with_indicators(
        self,
        symbol: str | None = None,
        timeframe: TimeFrame | None = None,
        days_back: int | None = None,
    ) -> tuple[HistoricalCsvResult, HistoricalCsvResult]:
        """Download normalized bars, then add indicators and save both CSVs."""
        bars_result = self.download_historical_bars(
            symbol=symbol,
            timeframe=timeframe,
            days_back=days_back,
        )
        indicator_result = self.add_indicators(
            bars_result.dataframe,
            output_name=self._default_filename(
                prefix="historical_bars_with_indicators",
                symbol=symbol or self.cfg.symbol,
                timeframe=timeframe or self.cfg.history_timeframe,
                days_back=self.cfg.history_days_back if days_back is None else days_back,
            ),
        )
        return bars_result, indicator_result

    def _save_csv(self, df: pd.DataFrame, output_name: str) -> Path:
        """Persist a DataFrame to the historical data directory."""
        csv_path = self.output_dir / output_name
        df.to_csv(csv_path, index_label="timestamp")
        return csv_path

    @staticmethod
    def _find_datetime_column(df: pd.DataFrame) -> str:
        """Find a datetime-like column in a reset Alpaca response."""
        for col in df.columns:
            if "time" in str(col).lower() or "date" in str(col).lower():
                return str(col)
        raise ValueError("Could not find a timestamp column in historical bars DataFrame.")

    @staticmethod
    def _require_ohlc(df: pd.DataFrame) -> None:
        """Validate that a DataFrame can receive OHLC indicators."""
        required = {"open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Historical bars are missing required columns: {sorted(missing)}")

    @staticmethod
    def _symbol_from_frame(df: pd.DataFrame) -> str | None:
        """Return the first symbol value from a DataFrame when available."""
        if "symbol" not in df.columns or df["symbol"].empty:
            return None
        return str(df["symbol"].iloc[0])

    @staticmethod
    def _default_filename(
        prefix: str,
        symbol: str,
        timeframe: TimeFrame,
        days_back: int,
    ) -> str:
        """Build a stable, filesystem-safe CSV filename."""
        generated_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        symbol_label = HistoricalBarsCSVGenerator._slug(symbol)
        timeframe_label = HistoricalBarsCSVGenerator._timeframe_label(timeframe)
        return f"{prefix}_{symbol_label}_{timeframe_label}_{days_back}d_{generated_at}.csv"

    @staticmethod
    def _slug(value: str) -> str:
        """Convert arbitrary text to a compact filename component."""
        return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

    @staticmethod
    def _timeframe_label(timeframe: TimeFrame) -> str:
        """Return a concise TimeFrame label, such as ``15Min``."""
        amount = getattr(timeframe, "amount", None)
        unit = getattr(timeframe, "unit", None)
        unit_value = getattr(unit, "value", unit)
        if amount and unit_value:
            return HistoricalBarsCSVGenerator._slug(f"{amount}{unit_value}")
        return HistoricalBarsCSVGenerator._slug(str(timeframe))


if __name__ == "__main__":
    generator = HistoricalBarsCSVGenerator()
    bars_csv, indicators_csv = generator.download_with_indicators()
    print(f"Saved historical bars CSV: {bars_csv.csv_path}")
    print(f"Saved indicator CSV: {indicators_csv.csv_path}")
