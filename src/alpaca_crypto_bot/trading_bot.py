# trading_bot.py
"""Alpaca Crypto Trading Bot (SMA/ATR/RSI with trailing stop)

This module implements a production‑oriented crypto trading bot for Alpaca that:

- Fetches historical OHLCV bars and computes **SMA**, **ATR**, and **RSI** indicators.
- Consumes **live** 1‑minute bars via Alpaca’s websocket, aggregates them into configurable
  N‑minute bars, and runs a deterministic entry/exit policy:
    • **Entry**: SMA_short > SMA_medium > SMA_long and RSI > 50, with position size
      derived from account equity × `risk_percentage`.
    • **Exit**: **ATR‑based trailing stop** that updates as price advances; stopout
      triggers a SELL.
- Places **LIMIT** orders for BUY/SELL through Alpaca’s trading API.
- Persists operational events to:
    • **Structured JSON logs** (stdout) using a small logger (`logging_setup.LOG`).
    • **Parquet analytics dataset** using `ParquetSink` (e.g., `analytics/trades`, `analytics/equity`,
      `analytics/stop_updates`), partitioned by date and compatible with local FS or S3.
    • Optional **CSV files** for development/tests (toggle with `enable_csv_logs`).

Key design choices
------------------
- **Isolation of side‑effects**: Indicator math is pure (`add_indicators` is `@staticmethod`),
  useful for backtests and unit tests.
- **Robust streaming**: Alpaca `.run()` is executed in background threads to avoid nested
  event loop issues; shutdown is graceful.
- **Append‑only analytics**: Each event is written as a Parquet row; CSV persists a rolling
  table for human inspection during development.
- **Timezones**: UTC timestamps for logs/analytics; data fetch uses `timezone` from config
  for the `start` anchor.

Environment variables
---------------------
- `ALPACA_API_KEY`, `ALPACA_API_SECRET` (or pass explicitly).
- Optional: `ENV` and `APP_VERSION` for log enrichment.

See also
--------
- `alpaca_crypto_bot/parquet_sink.py` for Parquet writing.
- `alpaca_crypto_bot/logging_setup.py` for JSON logging to stdout.

This file defines:
- `TradingBotConfig`: parameters for indicators, risk, aggregation, logging, analytics.
- `TradingBot`: the live trading engine with account/data access, indicator calc, trade logic,
  live streaming, and logging/analytics integration.
"""
from __future__ import annotations

import os, logging
from contextlib import suppress
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, UTC
from typing import List, Optional

import pandas as pd
import pandas_ta as ta
import numpy as np
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.historical.crypto import CryptoHistoricalDataClient
from alpaca.trading.stream import TradingStream
from alpaca.data.live.crypto import CryptoDataStream

from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoLatestQuoteRequest,
)
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
)
from alpaca.trading.enums import (
    OrderSide,
    OrderType,
    TimeInForce,
    QueryOrderStatus,
)
from alpaca.common.exceptions import APIError

from alpaca_crypto_bot.logging_setup import LOG, get_logger
#from alpaca_crypto_bot.parquet_sink import ParquetSink
from alpaca_crypto_bot.parquet_sink import BufferedParquetSink, BufferedParquetSinkConfig


@dataclass
class TradingBotConfig:
    """Configuration container for :class:`TradingBot`.

    Parameters
    ----------
    symbol : str, default "XRP/USD"
        Quote‑currency trading symbol used across data and trading endpoints.
    symbol_alt : str, default "XRPUSD"
        Alternative symbol format sometimes used by Alpaca positions API.
    paper : bool, default True
        If True, targets Alpaca paper trading; otherwise live trading.
    timezone : str, default "America/New_York"
        IANA timezone used to compute the `start` time for historical bars.

    donchian_length : int, default 20
        Lookback window for the Donchian Channel upper band.
    atr_period : int, default 14
        Window for Average True Range.
    rsi_period : int, default 14
        Window for Relative Strength Index.

    stop_multiplier : float, default 15.0
        ATR multiple used to compute trailing stop (stop = close − ATR × multiplier).
    risk_percentage : float, default 0.001
        Fraction of account equity used to size a new position (e.g., 0.001 = 0.1%).

    history_days_back : int, default 365
        Lookback horizon for initial historical bars.
    history_timeframe : TimeFrame, default 3‑minute
        Timeframe for initial historical bars and ongoing bar aggregation target.

    bar_agg_minutes : int, default 3
        Number of 1‑minute bars to aggregate into a synthetic bar used by the
        trading logic (must match `history_timeframe` minutes).

    trade_api_url, trade_api_wss, data_api_url, stream_data_wss : str
        Endpoint overrides primarily for paper/live selection.

    logs_dir : str, default "./logs"
        Directory for development CSV logs (trade/equity/stop). In production you
        typically disable CSV and rely on JSON logs + Parquet analytics.

    Derived Paths
    -------------
    trade_log_path, stop_change_log_path, equity_log_path : str
        CSV paths resolved at `__post_init__`.

    Analytics & Logging
    -------------------
    analytics_uri : str, default "./analytics"
        Base URI for Parquet analytics datasets. Supports local paths or S3 URIs
        (e.g., "s3://bucket/prefix").
    enable_csv_logs : bool, default True
        If True, also write CSV logs (useful for tests/dev). Disable in production.
    log_level : str, default "INFO"
        Python logging level name for the structured logger.

    Notes
    -----
    - Parquet writing requires `pyarrow`.
    - JSON logs are emitted to stdout and are platform‑friendly (Render/Fly/etc.).
    """

    symbol: str = "XRP/USD"
    symbol_alt: str = "XRPUSD"  # Some endpoints return this shape in positions
    paper: bool = True
    timezone: str = "America/New_York"

    # Indicators
    donchian_length: int = 20  # Donchian Channel lookback window
    atr_period: int = 14
    rsi_period: int = 14

    # Risk / money management
    stop_multiplier: float = 15.0  # ATR multiple
    risk_percentage: float = 0.001  # fraction of equity per trade

    # Entry filter thresholds
    adx_period: int = 14
    adx_threshold: float = 25.0       # ADX must exceed this for entry (0 disables)
    vol_sma_period: int = 20
    vol_surge_factor: float = 1.5     # volume must exceed vol_surge_factor × Vol_SMA (0 disables)
    cooldown_bars: int = 20           # bars to wait after a stop-out before re-entry
    max_drawdown_limit: float = 0.20  # global peak-to-trough drawdown threshold
    max_drawdown_24h_limit: float = 0.10  # rolling 24h drawdown threshold

    # Data settings
    history_days_back: int = 365
    history_timeframe: TimeFrame = TimeFrame(amount=15, unit=TimeFrameUnit.Minute)  # matches your 3-min aggregation

    # Streaming aggregation of 1-min bars to N-minute bars
    bar_agg_minutes: int = int(os.getenv("BAR_GROUP_MINUTES", "3"))  # keep as in your code (previously 15 in docstring)

    # API endpoints (override if needed)
    trade_api_url: str = "https://paper-api.alpaca.markets"
    trade_api_wss: str = "wss://paper-api.alpaca.markets/stream"
    data_api_url: str = "https://data.alpaca.markets"
    stream_data_wss: str = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"

    # Logging paths
    logs_dir: str = "./logs"
    trade_log_path: str = field(init=False)
    stop_change_log_path: str = field(init=False)
    equity_log_path: str = field(init=False)
    
    analytics_uri: str = "./analytics"   # local dir or s3://bucket/prefix
    enable_csv_logs: bool = True         # keep CSV during dev/tests
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Post-initialization hook for `TradingBotConfig`.

        This method is automatically called after the dataclass has been
        instantiated. It ensures that the logging directory exists and sets up
        default file paths for storing CSV logs (trades, stop-loss changes, and
        equity snapshots).

        Behavior
        --------
        - Creates the directory defined in ``self.logs_dir`` if it does not exist.
        - Populates the following attributes with absolute file paths:
            * ``trade_log_path``: Path to the CSV file where executed trades
              (BUY/SELL actions) are recorded.
            * ``stop_change_log_path``: Path to the CSV file where trailing
              stop-loss updates are stored.
            * ``equity_log_path``: Path to the CSV file where realized equity
              and PnL snapshots are persisted.

        Raises
        ------
        OSError
            If the directory cannot be created (e.g., due to permission issues).

        Example
        -------
        >>> cfg = TradingBotConfig(logs_dir="./logs")
        >>> cfg.trade_log_path
        './logs/live_trade_log.csv'
        >>> cfg.stop_change_log_path
        './logs/live_stoploss_change_log.csv'
        >>> cfg.equity_log_path
        './logs/live_equity_log.csv'

        Notes
        -----
        - This hook overrides the default `field(init=False)` values with
          computed file paths that depend on ``logs_dir``.
        - Ensures the target directory is present before writing logs, which
          prevents runtime errors when persisting CSV or Parquet files.
        """
        # Create the logs directory if it does not already exist.
        # `exist_ok=True` prevents errors if the directory is already there.
        os.makedirs(self.logs_dir, exist_ok=True)

        # Define CSV file paths relative to the logging directory.
        # These are set after initialization because they depend on `logs_dir`.
        self.trade_log_path = os.path.join(self.logs_dir, "live_trade_log.csv")
        self.stop_change_log_path = os.path.join(self.logs_dir, "live_stoploss_change_log.csv")
        self.equity_log_path = os.path.join(self.logs_dir, "live_equity_log.csv")



class TradingBot:
    """Live Alpaca crypto trading engine implementing SMA/ATR/RSI logic.

    This class encapsulates:
      - Account and order management through Alpaca’s Trading API.
      - Historical and live market data access through Alpaca’s Data API.
      - SMA/ATR/RSI indicator computation and trading rules.
      - Live streaming of 1‑minute bars with aggregation to N‑minute bars.
      - Structured JSON logging to stdout and Parquet analytics datasets.
      - Optional CSV logging for development/tests.

    Typical usage
    -------------
    >>> cfg = TradingBotConfig(symbol="XRP/USD", risk_percentage=0.001)
    >>> bot = TradingBot(config=cfg)
    >>> asyncio.run(bot.run())

    Threading and asyncio
    ---------------------
    Alpaca stream clients use their own event loops internally. To avoid
    conflicts (`asyncio.run() cannot be called from a running event loop`),
    this bot runs each stream’s `.run()` in a **background thread** via
    `loop.run_in_executor(None, stream.run)`, while coordinating handlers
    on the main asyncio loop.

    Logging & Analytics
    -------------------
    - `LOG` emits one JSON object per event (e.g., "startup", "trade_event",
      "equity_snapshot", "stop_trail_update", "parquet_write_error").
    - `ParquetSink` writes one row per event into partitioned datasets under
      `analytics_uri`, e.g.:
        `analytics/trades/dt=YYYY-MM-DD/<uuid>.parquet`
    - CSV files remain enabled by default for dev/tests (`enable_csv_logs=True`).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        config: Optional[TradingBotConfig] = None,
    ) -> None:
        """Initialize clients, streams, stateful DataFrames, and logging sinks.

        Parameters
        ----------
        api_key : str, optional
            Alpaca API key. If not provided, read from `ALPACA_API_KEY`.
        api_secret : str, optional
            Alpaca API secret. If not provided, read from `ALPACA_SECRET_KEY`.
        config : TradingBotConfig, optional
            Configuration. If omitted, uses defaults suitable for paper trading.

        Raises
        ------
        ValueError
            If API key/secret are not provided and not found in environment.
        """
        self.cfg = config or TradingBotConfig()
        
        # Initialize logger and sink
        get_logger().setLevel(getattr(logging, self.cfg.log_level.upper(), logging.INFO))
        # Create Parquet sink (buffered)
        self.sink = BufferedParquetSink(
            BufferedParquetSinkConfig(
                base_uri=self.cfg.analytics_uri,
                make_dirs=True,
                partition_by_hour=False,         # set True if high event-rate
                compression=os.getenv("PARQUET_COMPRESSION", "zstd"),
                flush_every_n=int(os.getenv("PARQUET_FLUSH_EVERY_N", "500")),
                flush_every_seconds=int(os.getenv("PARQUET_FLUSH_EVERY_SECONDS", "3600")),
                max_buffer_bytes=int(os.getenv("PARQUET_MAX_BUFFER_BYTES", str(8 * 1024 * 1024))),
                retries=int(os.getenv("PARQUET_RETRIES", "3")),
                backoff_seconds=float(os.getenv("PARQUET_BACKOFF_SECONDS", "0.75")),
                start_background_flusher=True,
            )
        )
        LOG.info("parquet_sink_ready", extra={"base_uri": self.cfg.analytics_uri})
        
        LOG.info("startup", extra={
            "symbol": getattr(self.cfg, "symbol", "UNKNOWN"),
            "paper": getattr(self.cfg, "paper", True),
            "donchian_length": getattr(self.cfg, "donchian_length", 20),
            "atr_period": getattr(self.cfg, "atr_period", None),
            "rsi_period": getattr(self.cfg, "rsi_period", None),
            "stop_multiplier": self.cfg.stop_multiplier,
            "analytics_uri": self.cfg.analytics_uri,
        })

        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.api_secret = api_secret or os.getenv("ALPACA_SECRET_KEY")

        if not self.api_key:
            raise ValueError("Missing Alpaca API key. Provide `api_key` or set ALPACA_API_KEY.")
        if not self.api_secret:
            raise ValueError("Missing Alpaca API secret. Provide `api_secret` or set ALPACA_API_SECRET.")

        # Clients
        self.trade_client = TradingClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            paper=self.cfg.paper,
            url_override=self.cfg.trade_api_url,
        )
        self.hist_client = CryptoHistoricalDataClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            url_override=self.cfg.data_api_url,
        )

        # Streams (created in run())
        self.crypto_stream: Optional[CryptoDataStream] = None
        self.trade_stream: Optional[TradingStream] = None

        # State / dataframes
        self.historical_df: Optional[pd.DataFrame] = None
        self.trade_log_df = pd.DataFrame(columns=["timestamp", "action", "symbol", "price", "quantity", "stop_loss"])
        self.stop_change_log_df = pd.DataFrame(columns=["timestamp", "stop_loss", "symbol", "quantity", "cost", "new_price"])
        self.equity_log_df = pd.DataFrame(columns=["timestamp", "equity_change", "total_equity"])
        
        # Initialize logging DataFrame
        self.trade_log_df = pd.DataFrame({
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "action": pd.Series(dtype="string"),
            "symbol": pd.Series(dtype="string"),
            "price": pd.Series(dtype="float64"),
            "quantity": pd.Series(dtype="float64"),
            "stop_loss": pd.Series(dtype="float64"),
        })

        self.equity_log_df = pd.DataFrame({
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "equity_change": pd.Series(dtype="float64"),
            "total_equity": pd.Series(dtype="float64"),
        })

        self.stop_change_log_df = pd.DataFrame({
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "stop_loss": pd.Series(dtype="float64"),
            "symbol": pd.Series(dtype="string"),
            "quantity": pd.Series(dtype="float64"),
            "cost": pd.Series(dtype="float64"),
            "new_price": pd.Series(dtype="float64"),
        })

        # Phase 2 Take Profit / Peak Equity / Circuit Breaker states
        self._tp1_triggered: bool = False
        self._tp2_triggered: bool = False
        self._entry_price: float = 0.0
        self._initial_qty: float = 0.0
        self._initial_stop: float = 0.0
        self._peak_equity: float = 0.0
        self._equity_history_24h: List[Tuple[pd.Timestamp, float]] = []
        self._circuit_breaker_triggered: bool = False

        # Recover last state if an open position exists and logs present
        self._maybe_load_logs()

        # Cooldown state: bars remaining before re-entry is allowed after a stop-out
        self._cooldown_remaining: int = 0

    # ---------- Setup & Utilities ----------

    def _maybe_load_logs(self) -> None:
        """Restore CSV logs if a position exists, and sync the trailing stop.

        Behavior
        --------
        If the account currently has open positions and CSV logs exist, this will:
        1) Load `trade_log_df` and `stop_change_log_df` from disk.
        2) If the last recorded stop in the stop‑change log is greater than the stop
           in the last trade row, update the trade log’s stop to match (resume trail).
        3) Persist the updated trade log CSV.

        Notes
        -----
        - This method is a best‑effort helper; any error will be surfaced as a warning.
        - Parquet analytics do not need restoration; they are append‑only artifacts.
        """
        try:
            positions = self.get_all_positions()
            active_pos = None
            if positions:
                for pos in positions:
                    if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                        active_pos = pos
                        break

            if active_pos:
                if os.path.exists(self.cfg.trade_log_path):
                    self.trade_log_df = pd.read_csv(self.cfg.trade_log_path)
                if os.path.exists(self.cfg.stop_change_log_path):
                    self.stop_change_log_df = pd.read_csv(self.cfg.stop_change_log_path)
                
                # Recover TP state from trade logs
                if not self.trade_log_df.empty:
                    buy_df = self.trade_log_df[(self.trade_log_df["action"] == "BUY") & (self.trade_log_df["symbol"] == self.cfg.symbol)]
                    if not buy_df.empty:
                        last_buy = buy_df.iloc[-1]
                        self._entry_price = float(last_buy["price"])
                        self._initial_qty = float(last_buy["quantity"])
                        self._initial_stop = float(last_buy["stop_loss"])
                        
                        # Find subsequent sells
                        buy_idx = buy_df.index[-1]
                        subsequent_sells = self.trade_log_df.loc[buy_idx+1:]
                        subsequent_sells = subsequent_sells[subsequent_sells["action"].str.startswith("SELL")]
                        
                        current_qty = float(active_pos.qty)
                        num_sells = len(subsequent_sells)
                        if num_sells >= 2 or current_qty <= self._initial_qty * 0.45:
                            self._tp1_triggered = True
                            self._tp2_triggered = True
                        elif num_sells == 1 or current_qty <= self._initial_qty * 0.75:
                            self._tp1_triggered = True
                            self._tp2_triggered = False
                        else:
                            self._tp1_triggered = False
                            self._tp2_triggered = False

                # sync latest stop into last trade log row
                if not self.stop_change_log_df.empty and not self.trade_log_df.empty:
                    last_stop = self.stop_change_log_df.iloc[-1]["stop_loss"]
                    if last_stop > self.trade_log_df.iloc[-1]["stop_loss"]:
                        self.trade_log_df.iloc[-1, self.trade_log_df.columns.get_loc("stop_loss")] = last_stop
                        self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
        except Exception as e:
            print(f"[warn] Could not restore logs: {e}")
            
    # ---------- Helper Functions ----------
    def _append_row(self, df: pd.DataFrame, row: dict) -> None:
        """Append a single row to a typed DataFrame without dtype churn.

        This helper normalizes:
        - Missing numeric values to `np.nan` (to preserve float dtypes).
        - Missing strings to `pd.NA` (to preserve `StringDtype`).
        - Datetime values to timezone‑aware `pd.Timestamp` in UTC.

        Parameters
        ----------
        df : pandas.DataFrame
            Target DataFrame with pre‑declared dtypes.
        row : dict
            Row values keyed by column name. Missing keys become NA/NaN.

        Notes
        -----
        This avoids Pandas warnings about concat with empty/all‑NA frames and keeps
        your schema stable across appends.
        """
        # Normalize missing values so float columns get NaN (not None), strings get <NA>
        normalized = {}
        for col in df.columns:
            val = row.get(col, pd.NA)
            if val is None:
                val = pd.NA
            # Float columns should get np.nan (not pd.NA) to keep dtype float64
            if pd.api.types.is_float_dtype(df[col].dtype):
                if val is pd.NA:
                    val = np.nan
                else:
                    val = float(val)
            # Datetime columns: ensure Timestamp with tz if needed
            elif pd.api.types.is_datetime64_any_dtype(df[col].dtype):
                if val is pd.NA:
                    # if missing, use now(UTC) for logs with timestamp; else leave as NA for other tables
                    val = pd.Timestamp(datetime.now(UTC))
                else:
                    val = pd.to_datetime(val)
            # String columns: ensure pandas StringDtype
            elif pd.api.types.is_string_dtype(df[col].dtype):
                if val is pd.NA:
                    val = pd.NA
                else:
                    val = str(val)
            normalized[col] = val

        # Create a Series with index matching columns (avoids concat path)
        s = pd.Series(normalized, index=df.columns)
        df.loc[len(df)] = s


    # ---------- Account & Orders ----------

    def get_all_positions(self):
        """Retrieve all currently open positions from the Alpaca Trading API.

        This method queries the connected Alpaca trading account for all
        active (open) crypto positions. A position represents an amount of a
        cryptocurrency currently held in the account.

        Returns
        -------
        list
            A list of position objects (dict-like) returned by the
            :class:`alpaca.trading.client.TradingClient`. If no positions
            are open, an empty list is returned.

        Raises
        ------
        alpaca.common.exceptions.APIError
            If the request to the Alpaca API fails due to authentication
            issues, rate limiting, or server errors.

        Example
        -------
        >>> positions = bot.get_all_positions()
        >>> for p in positions:
        ...     print(p.symbol, p.qty)
        """
        # Calls Alpaca's trading API to fetch all open positions
        return self.trade_client.get_all_positions()

    def close_all_positions(self):
        """Close all currently open positions and cancel outstanding orders.

        This method sends a request to the Alpaca Trading API to:
        1. Close every open crypto position in the account.
        2. Cancel any outstanding (open) orders.

        Returns
        -------
        list
            A list of order objects representing the closing trades submitted
            to exit all open positions.

        Raises
        ------
        alpaca.common.exceptions.APIError
            If the API rejects the close positions request.

        Example
        -------
        >>> closed_orders = bot.close_all_positions()
        >>> print(f"Closed {len(closed_orders)} positions")
        """
        # Request Alpaca to close all open positions and cancel all orders.
        return self.trade_client.close_all_positions(cancel_orders=True)

    def get_all_open_orders(self):
        """Retrieve all currently open orders from the Alpaca Trading API.

        This method queries for active (unfilled) orders, allowing the bot to
        check whether there are existing pending trades before submitting new ones.

        Returns
        -------
        list
            A list of :class:`alpaca.trading.models.Order` objects representing
            currently open orders. Returns an empty list if none exist.

        Raises
        ------
        alpaca.common.exceptions.APIError
            If the API request fails.

        Example
        -------
        >>> open_orders = bot.get_all_open_orders()
        >>> for order in open_orders:
        ...     print(order.symbol, order.qty, order.status)
        """
        # Only request orders with status=OPEN
        params = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        return self.trade_client.get_orders(params)

    def get_account_equity(self) -> float:
        """Fetch the current account equity from the Alpaca Trading API.

        Queries the trading account for its current total equity (account value).
        This represents the **realized account balance** including both cash
        and the market value of open positions.

        Returns
        -------
        float
            The total equity (in USD) of the paper/live account, depending
            on the ``paper`` flag in the bot’s configuration.

        Raises
        ------
        alpaca.common.exceptions.APIError
            If the API request fails or authentication is invalid.

        Example
        -------
        >>> equity = bot.get_account_equity()
        >>> print(f"Current equity: ${equity:,.2f}")
        """
        # Request account info object from Alpaca Trading API
        account = self.trade_client.get_account()
        # Extract equity as a float (string -> float conversion required)
        return float(account.equity)

    # ---------- Market Data ----------

    def get_current_price(self, symbol: str, side: str = "ASK") -> float:
        """Return the latest quote price for `symbol`.

        Parameters
        ----------
        symbol : str
            e.g., "XRP/USD".
        side : {"ASK", "BID"}, default "ASK"
            Which side of the quote to return.

        Returns
        -------
        float
            Latest ask/bid price.

        Raises
        ------
        KeyError
            If the symbol is not present in the latest quote response.
        """
        req = CryptoLatestQuoteRequest(symbol_or_symbols=[symbol])
        latest = self.hist_client.get_crypto_latest_quote(req)
        if side.upper() == "BID":
            return latest[symbol].bid_price
        return latest[symbol].ask_price

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: TimeFrame,
        days_back: int,
    ) -> pd.DataFrame:
        """Fetch historical bars for `symbol` from Alpaca’s crypto data API.

        Parameters
        ----------
        symbol : str
            Trading symbol, e.g. "XRP/USD".
        timeframe : TimeFrame
            Target bar timeframe (e.g., 3‑minute).
        days_back : int
            Days to look back from `now` (in `self.cfg.timezone`).

        Returns
        -------
        pandas.DataFrame
            Indexed by `timestamp` with OHLCV columns (and any vendor extras).
            MultiIndex responses are normalized to a DatetimeIndex.

        Notes
        -----
        This function is used both to prime the historical buffer at startup and
        as a utility in backtests/scripts.
        """
        now = datetime.now(ZoneInfo(self.cfg.timezone))
        req = CryptoBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=timeframe,
            start=now - timedelta(days=days_back),
        )
        df = self.hist_client.get_crypto_bars(req).df
        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")
        else:
            df.index = pd.to_datetime(df.index)
        return df

    # ---------- Indicators ----------

    @staticmethod
    def add_indicators(
        df: pd.DataFrame,
        donchian_length: int,
        atr_period: int,
        rsi_period: int,
    ) -> pd.DataFrame:
        """Compute Donchian/ATR/RSI indicators on a copy of `df` using pandas-ta.

        Parameters
        ----------
        df : pandas.DataFrame
            OHLCV table; must include 'high', 'low', 'close'.
        donchian_length : int
            Lookback window for the Donchian Channel upper band.
        atr_period : int
            ATR rolling window.
        rsi_period : int
            RSI rolling window.

        Returns
        -------
        pandas.DataFrame
            Copy of `df` with added columns: `DC_Upper`, `ATR`, `RSI`,
            `ADX_14`, `Vol_SMA_20`, and `ATR_Percentile`.

        Notes
        -----
        - This is a pure function (no side‐effects) and is shared with the backtester.
        - Uses pandas_ta for indicator calculations.
        """
        d = df.copy()
        
        # Standardize types to numeric to avoid pandas-ta errors
        for col in ["open", "high", "low", "close", "volume"]:
            if col in d.columns:
                d[col] = pd.to_numeric(d[col], errors="coerce")

        # Donchian Channel (upper band)
        dc_df = ta.donchian(d["high"], d["low"], lower_length=donchian_length, upper_length=donchian_length)
        if dc_df is not None and not dc_df.empty:
            dcu_col = f"DCU_{donchian_length}_{donchian_length}"
            if dcu_col in dc_df.columns:
                d["DC_Upper"] = dc_df[dcu_col]
            else:
                d["DC_Upper"] = pd.Series(np.nan, index=d.index)
        else:
            d["DC_Upper"] = pd.Series(np.nan, index=d.index)

        # ATR
        atr_series = ta.atr(
            high=d["high"],
            low=d["low"],
            close=d["close"],
            length=atr_period,
        )
        if atr_series is not None:
            atr_series.index = d.index
            d["ATR"] = atr_series
        else:
            d["ATR"] = pd.Series(np.nan, index=d.index)

        # RSI
        rsi_series = ta.rsi(d["close"], length=rsi_period)
        if rsi_series is not None:
            rsi_series.index = d.index
            d["RSI"] = rsi_series
        else:
            d["RSI"] = pd.Series(np.nan, index=d.index)

        # ADX (trend strength)
        adx_df = ta.adx(high=d["high"], low=d["low"], close=d["close"], length=14)
        if adx_df is not None and not adx_df.empty:
            adx_col = [c for c in adx_df.columns if c.startswith("ADX_")]
            if adx_col:
                d["ADX_14"] = adx_df[adx_col[0]]
            else:
                d["ADX_14"] = pd.Series(np.nan, index=d.index)
        else:
            d["ADX_14"] = pd.Series(np.nan, index=d.index)

        # Volume SMA
        if "volume" in d.columns:
            vol_sma = ta.sma(d["volume"], length=20)
            if vol_sma is not None:
                d["Vol_SMA_20"] = vol_sma
            else:
                d["Vol_SMA_20"] = pd.Series(np.nan, index=d.index)
        else:
            d["Vol_SMA_20"] = pd.Series(np.nan, index=d.index)

        # ATR Percentile (rolling 100-bar percentile rank)
        if "ATR" in d.columns:
            d["ATR_Percentile"] = d["ATR"].rolling(window=100).rank(pct=True) * 100.0
        else:
            d["ATR_Percentile"] = pd.Series(np.nan, index=d.index)

        return d

    # ---------- Logging ----------

    def log_trade(self, action: str, symbol: str, price: float, quantity: float, stop_loss: float | None = None) -> None:
        """Record a trade event to JSON logs, Parquet analytics, and (optionally) CSV.

        Writes
        ------
        - JSON: `event="trade_event"` with fields (action, symbol, price, quantity,
          stop_loss, realized_equity, available_equity).
        - Parquet: dataset `trades` under `analytics_uri`.
        - CSV (if `enable_csv_logs=True`): appends to `trade_log_df` and persists
          to `trade_log_path`.

        Parameters
        ----------
        action : {"BUY", "SELL", "SELL_SL"}
            Trade action.
        symbol : str
            Instrument symbol.
        price : float
            Limit price used for the order.
        quantity : float
            Notional quantity of the order.
        stop_loss : float, optional
            Trailing stop level associated with the position, if applicable.
        """
        ts = pd.Timestamp(datetime.now(UTC))
        row = {
            "timestamp": ts,
            "action": action,
            "symbol": symbol,
            "price": float(price),
            "quantity": float(quantity),
            "stop_loss": (float(stop_loss) if stop_loss is not None else np.nan),
            "realized_equity": float(getattr(self, "realized_equity", np.nan)),
            "available_equity": float(getattr(self, "available_equity", np.nan)),
        }
        LOG.info("trade_event", extra={"action": action, **row})
        
        # Parquet (buffered) analytics
        try:
            self.sink.write(
                "trades",
                {
                    "action": action, "symbol": symbol,
                    "price": float(price), "quantity": float(quantity),
                    "stop_loss": (float(stop_loss) if stop_loss is not None else None),
                },
                ts.to_pydatetime(),
            )
        except Exception as e:
            LOG.error("parquet_write_error", extra={"dataset": "trades", "message": str(e)})
            
        # keep your CSV behavior (so existing tests keep passing)
        self._append_row(self.trade_log_df, {"timestamp": ts, **row})
        if self.cfg.enable_csv_logs:
            self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
        print(f"[log] {action} {quantity} {symbol} @ {price} SL={stop_loss}")

    def log_equity(self, equity_change, total_equity):
        """Record an equity snapshot to JSON logs, Parquet analytics, and CSV (opt).

        Writes
        ------
        - JSON: `event="equity_snapshot"` with (equity_change, total_equity).
        - Parquet: dataset `equity`.
        - CSV (if enabled): appends to `equity_log_df` and persists to `equity_log_path`.

        Parameters
        ----------
        equity_change : float
            Realized PnL change from the last event (can be negative).
        total_equity : float
            Current account equity after applying realized PnL.
        """
        ts = pd.Timestamp(datetime.now(UTC))
        row = {"equity_change": float(equity_change), "total_equity": float(total_equity)}
        LOG.info("equity_snapshot", extra=row)
        try:
            self.sink.write(
                "equity",
                {"equity_change": float(equity_change), "total_equity": float(total_equity)},
                ts.to_pydatetime(),
            )
        except Exception as e:
            LOG.error("parquet_write_error", extra={"dataset": "equity", "message": str(e)})
        self._append_row(self.equity_log_df, {"timestamp": ts, **row})
        if self.cfg.enable_csv_logs:
            self.equity_log_df.to_csv(self.cfg.equity_log_path, index=False)
        print(f"[equity] Δ={equity_change}, total={total_equity}")

    def log_stoploss_change(self, stop_loss: float, symbol: str, quantity: float, cost: float, new_price: float) -> None:
        """Record a trailing stop update (live trading).

        Emits a structured log and appends a Parquet row to the `stop_updates`
        dataset whenever the active trailing stop for an open position is raised.
        This is called after the stop is recomputed and found to be higher than
        the last stored stop (i.e., the trail advanced).

        Why log stop updates?
            - For auditability (what moved the stop, when, and to what value).
            - For performance analytics (e.g., how often the trail advanced, and by how much).
            - For incident reviews (correlate with fills and price action).

        Args:
            stop_loss (float): The new trailing stop level (must be >= previous stop).
            symbol (str): Trading symbol (e.g., "XRP/USD").
            quantity (float): Position size protected by this stop at update time.
            cost (float): Entry price (or cost basis) of the position.
            new_price (float): Latest observed market price when the stop advanced.

        Side Effects:
            - Emits a structured INFO log: `stop_trail_update`.
            - Writes one Parquet row into the `stop_updates` dataset (append-only).
            - Optionally updates CSV (`stop_change_log_df`) if CSV logging is enabled.

        Notes:
            - Parquet persistence errors are logged and ignored; they never interrupt trading.
            - The CSV path (`stop_change_log_path`) is mainly for local development or tests.

        Example:
            >>> self.log_stoploss_change(2.45, "XRP/USD", 150.0, 2.10, 2.60)
        """
        ts = pd.Timestamp(datetime.now(UTC))
        row = {
            "stop_loss": float(stop_loss),
            "symbol": symbol,
            "quantity": float(quantity),
            "cost": float(cost),
            "new_price": float(new_price),
        }

        # Structured log for operators/observability backends
        LOG.info("stop_trail_update", extra=row)

        # Append to Parquet analytics (append-only)
        try:
            self.sink.write(
                "stop_updates",
                {
                    "stop_loss": float(stop_loss), "symbol": symbol,
                    "quantity": float(quantity), "cost": float(cost),
                    "new_price": float(new_price),
                },
                ts.to_pydatetime(),
            )
        except Exception as e:
            LOG.error("parquet_write_error", extra={"dataset": "stop_updates", "message": str(e)})

        # Keep local CSV (useful for dev/tests)
        self._append_row(self.stop_change_log_df, {"timestamp": ts, **row})
        if self.cfg.enable_csv_logs:
            self.stop_change_log_df.to_csv(self.cfg.stop_change_log_path, index=False)

        

    # ---------- Trading ----------

    def submit_limit(self, side: OrderSide, symbol: str, qty: float, limit_price: float):
        """Submit a GTC **LIMIT** order to Alpaca.

        Parameters
        ----------
        side : OrderSide
            BUY or SELL.
        symbol : str
            Instrument symbol.
        qty : float
            Order quantity (Alpaca accepts str/decimal internally; float is fine here).
        limit_price : float
            Limit price.

        Returns
        -------
        Order
            Alpaca order object on success.

        Raises
        ------
        alpaca.common.exceptions.APIError
            On API failure (surfaced by caller).
        """
        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            limit_price=limit_price,
            side=side,
            type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
        )
        return self.trade_client.submit_order(order_data=req)

    def live_trade(self, action: str, symbol: str, quantity: float, price: float):
        """Convenience wrapper to place a LIMIT BUY/SELL with the given `price`.

        Parameters
        ----------
        action : {"BUY", "SELL"}
            Order side.
        symbol : str
            Instrument symbol.
        quantity : float
            Order quantity.
        price : float
            Limit price.

        Returns
        -------
        Optional[Order]
            Submitted order on success; `None` if an API error occurred.
        """
        try:
            if action.upper() == "BUY":
                return self.submit_limit(OrderSide.BUY, symbol, quantity, price)
            elif action.upper() == "SELL":
                return self.submit_limit(OrderSide.SELL, symbol, quantity, price)
        except APIError as e:
            print(f"[api] trade error: {e}")
        return None

    async def trade_logic(self, data: pd.DataFrame) -> None:
        """Evaluate entry/exit and issue orders + logs for the latest bar.

        Logic
        -----
        - **Entry** (no open position, no open orders):
            Close breaks above prior bar's Donchian Upper Channel **and** RSI > 50 ⇒
            BUY with quantity = (account_equity × risk_percentage) / ask.
            Initialize trailing stop at `ask − ATR × adaptive_stop_multiplier`.
        - **Manage** (have position, no open orders):
            Trail stop to `close − ATR × stop_multiplier` if higher than current stop.
            If current **bid ≤ stop**, SELL at bid and log realized PnL.

        Side‑effects
        ------------
        - Emits JSON logs for decision points and outcomes.
        - Writes Parquet rows for trades, equity snapshots, and stop updates.
        - Optionally updates CSV logs (development/tests).

        Parameters
        ----------
        data : pandas.DataFrame
            Historical buffer including the most recent aggregated bar and indicators.
        """
        # === 1) Circuit Breaker Check ===
        if self._circuit_breaker_triggered:
            print("[logic] circuit breaker is active; trading halted.")
            return

        price_bid = self.get_current_price(self.cfg.symbol, side="BID")

        try:
            current_equity = self.get_account_equity()
        except Exception as e:
            print(f"[logic] error getting account equity: {e}")
            current_equity = 0.0

        if current_equity > 0.0:
            if self._peak_equity == 0.0:
                self._peak_equity = current_equity
            else:
                self._peak_equity = max(self._peak_equity, current_equity)
                
            global_drawdown = (self._peak_equity - current_equity) / self._peak_equity
            if global_drawdown > self.cfg.max_drawdown_limit:
                self._circuit_breaker_triggered = True
                print(f"[circuit_breaker] Global drawdown limit breached ({global_drawdown:.2%}); shutting down.")
                positions_to_close = self.get_all_positions()
                sell_qty = 0.0
                for pos in positions_to_close:
                    if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                        sell_qty = float(pos.qty)
                self.close_all_positions()
                if sell_qty > 0.0:
                    self.log_trade("SELL_CB", self.cfg.symbol, price_bid, sell_qty)
                return

            now_ts = pd.Timestamp(datetime.now(UTC))
            self._equity_history_24h.append((now_ts, current_equity))
            cutoff = now_ts - timedelta(hours=24)
            self._equity_history_24h = [item for item in self._equity_history_24h if item[0] >= cutoff]
            
            peak_24h = max(item[1] for item in self._equity_history_24h)
            drawdown_24h = (peak_24h - current_equity) / peak_24h if peak_24h > 0 else 0.0
            if drawdown_24h > self.cfg.max_drawdown_24h_limit:
                self._circuit_breaker_triggered = True
                print(f"[circuit_breaker] 24h drawdown limit breached ({drawdown_24h:.2%}); shutting down.")
                positions_to_close = self.get_all_positions()
                sell_qty = 0.0
                for pos in positions_to_close:
                    if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                        sell_qty = float(pos.qty)
                self.close_all_positions()
                if sell_qty > 0.0:
                    self.log_trade("SELL_CB", self.cfg.symbol, price_bid, sell_qty)
                return

        latest = data.iloc[-1]
        price_ask = self.get_current_price(self.cfg.symbol, side="ASK")
        atr = latest["ATR"]
        rsi = latest["RSI"]

        positions = self.get_all_positions()
        open_orders = self.get_all_open_orders()

        # No position, no orders -> evaluate entry
        if not positions and not open_orders:
            # Decrement cooldown counter each bar
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
                print(f"[logic] cooldown: {self._cooldown_remaining} bars remaining")
                return

            print("[logic] evaluating entry ...")
            adx = latest.get("ADX_14", np.nan)
            vol = latest.get("volume", np.nan)
            vol_sma = latest.get("Vol_SMA_20", np.nan)

            # Gate 1: Donchian Channel Breakout + RSI momentum
            dc_upper_prev = data["DC_Upper"].iloc[-2] if len(data) >= 2 else np.nan
            breakout_ok = (not pd.isna(dc_upper_prev)) and (latest["close"] > dc_upper_prev)
            rsi_ok = (rsi > 50) if not pd.isna(rsi) else False
            # Gate 2: ADX trend strength (skip if threshold is 0; reject if NaN or below threshold)
            adx_ok = (self.cfg.adx_threshold <= 0 or (not pd.isna(adx) and adx > self.cfg.adx_threshold))
            # Gate 3: Volume surge confirmation (skip if factor is 0; reject if NaN or below surge)
            vol_ok = (
                self.cfg.vol_surge_factor <= 0
                or (not pd.isna(vol) and not pd.isna(vol_sma) and vol_sma > 0 and vol > self.cfg.vol_surge_factor * vol_sma)
            )

            if breakout_ok and rsi_ok and adx_ok and vol_ok:
                equity = self.get_account_equity()
                trade_size_usd = equity * self.cfg.risk_percentage
                qty = trade_size_usd / price_ask if price_ask > 0 else 0.0
                if qty <= 0:
                    print("[logic] qty<=0; skip")
                    return

                # Fetch asset precision dynamically for BUY order sizing
                try:
                    asset = self.trade_client.get_asset(self.cfg.symbol)
                    min_inc = getattr(asset, "min_trade_increment", None)
                    if min_inc is not None and min_inc > 0:
                        import math
                        decimals = max(0, int(round(-math.log10(min_inc))))
                    else:
                        decimals = 4
                except Exception as e:
                    print(f"[warn] could not query asset precision dynamically: {e}")
                    decimals = 4

                qty = round(qty, decimals)
                if qty <= 0:
                    print("[logic] rounded qty<=0; skip")
                    return

                # Calculate stop_loss based on adaptive ATR stop multiplier at entry
                atr_pct = latest.get("ATR_Percentile", np.nan)
                if pd.isna(atr_pct):
                    stop_mult = 3.5
                elif atr_pct < 30.0:
                    stop_mult = 2.5
                elif atr_pct <= 70.0:
                    stop_mult = 3.5
                else:
                    stop_mult = 5.0

                stop_loss = price_ask - (stop_mult * atr)
                order = self.live_trade("BUY", self.cfg.symbol, qty, price_ask)
                if order:
                    self._entry_price = price_ask
                    self._initial_qty = qty
                    self._initial_stop = stop_loss
                    self._tp1_triggered = False
                    self._tp2_triggered = False
                    self.log_trade("BUY", self.cfg.symbol, price_ask, qty, stop_loss)
                    self.log_stoploss_change(stop_loss, self.cfg.symbol, qty, price_ask, price_ask)
                return
            print(f"[logic] no entry: DC_Upper_prev={dc_upper_prev if not pd.isna(dc_upper_prev) else 'N/A'} close={latest['close']:.4f} RSI={rsi:.2f} ADX_14={adx if not pd.isna(adx) else 'N/A'} vol_ok={vol_ok}")
            return

        # Have a position (and no outstanding orders): manage trailing stop / TP
        if positions and not open_orders:
            if self.trade_log_df.empty:
                print("[logic] no trade log to manage stop.")
                return

            # Retrieve active position properties
            last_buy_df = self.trade_log_df[self.trade_log_df["action"] == "BUY"]
            if last_buy_df.empty:
                entry_price = self._entry_price if self._entry_price > 0 else float(self.trade_log_df.iloc[-1]["price"])
                initial_qty = self._initial_qty if self._initial_qty > 0 else float(self.trade_log_df.iloc[-1]["quantity"])
                initial_stop = self._initial_stop if self._initial_stop > 0 else float(self.trade_log_df.iloc[-1]["stop_loss"])
            else:
                last_buy = last_buy_df.iloc[-1]
                entry_price = self._entry_price if self._entry_price > 0 else float(last_buy["price"])
                initial_qty = self._initial_qty if self._initial_qty > 0 else float(last_buy["quantity"])
                initial_stop = self._initial_stop if self._initial_stop > 0 else float(last_buy["stop_loss"])

            current_stop = float(self.trade_log_df.iloc[-1]["stop_loss"])
            if pd.isna(current_stop):
                current_stop = initial_stop

            # Compute dynamic ATR stop multiplier
            atr_pct = latest.get("ATR_Percentile", np.nan)
            if pd.isna(atr_pct):
                stop_mult = 3.5
            elif atr_pct < 30.0:
                stop_mult = 2.5
            elif atr_pct <= 70.0:
                stop_mult = 3.5
            else:
                stop_mult = 5.0

            # Calculate asset precision
            try:
                asset = self.trade_client.get_asset(self.cfg.symbol)
                min_inc = getattr(asset, "min_trade_increment", None)
                if min_inc is not None and min_inc > 0:
                    import math
                    decimals = max(0, int(round(-math.log10(min_inc))))
                else:
                    decimals = 4
            except Exception as e:
                print(f"[warn] could not query asset precision dynamically: {e}")
                decimals = 4

            R = entry_price - initial_stop
            R = max(R, 1e-6)

            # Check TP1 trigger
            if not self._tp1_triggered and price_bid >= entry_price + R:
                qty_to_sell = round(initial_qty * 0.33, decimals)
                if qty_to_sell > 0:
                    order = self.live_trade("SELL", self.cfg.symbol, qty_to_sell, price_bid)
                    if order:
                        self._tp1_triggered = True
                        current_stop = entry_price
                        self.log_trade("SELL_TP1", self.cfg.symbol, price_bid, qty_to_sell, current_stop)
                        self.log_stoploss_change(current_stop, self.cfg.symbol, initial_qty - qty_to_sell, entry_price, price_ask)
                return

            # Check TP2 trigger
            elif self._tp1_triggered and not self._tp2_triggered and price_bid >= entry_price + 2.0 * R:
                qty_to_sell = round(initial_qty * 0.33, decimals)
                if qty_to_sell > 0:
                    order = self.live_trade("SELL", self.cfg.symbol, qty_to_sell, price_bid)
                    if order:
                        self._tp2_triggered = True
                        new_stop = latest["close"] - (stop_mult * atr)
                        current_stop = max(current_stop, new_stop)
                        self.log_trade("SELL_TP2", self.cfg.symbol, price_bid, qty_to_sell, current_stop)
                        self.log_stoploss_change(current_stop, self.cfg.symbol, initial_qty - 2.0 * qty_to_sell, entry_price, price_ask)
                return

            # Regular Trailing Stop update (only if not locked between TP1 and TP2)
            else:
                if not self._tp1_triggered or self._tp2_triggered:
                    new_stop = latest["close"] - (stop_mult * atr)
                    if new_stop > current_stop:
                        self.trade_log_df.iloc[-1, self.trade_log_df.columns.get_loc("stop_loss")] = new_stop
                        self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
                        
                        remaining_qty = initial_qty
                        for pos in positions:
                            if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                                remaining_qty = float(pos.qty)
                        
                        self.log_stoploss_change(new_stop, self.cfg.symbol, remaining_qty, entry_price, price_ask)
                        current_stop = new_stop

            # Stopout check (use bid to simulate exit)
            if price_bid <= current_stop:
                for pos in positions:
                    if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                        sell_qty = float(pos.qty)
                        order = self.live_trade("SELL", self.cfg.symbol, sell_qty, price_bid)
                        if order:
                            pnl = (price_bid - entry_price) * sell_qty
                            new_equity = self.get_account_equity() + pnl
                            self.log_trade("SELL_SL", self.cfg.symbol, price_bid, sell_qty)
                            self.log_equity(pnl, new_equity)
                            self._tp1_triggered = False
                            self._tp2_triggered = False
                            self._cooldown_remaining = self.cfg.cooldown_bars
                return

        print("[logic] no action")

    # ---------- Streaming ----------

    async def _aggregate_bars(self, one_minute_bars: List) -> pd.DataFrame:
        """Aggregate `bar_agg_minutes` 1‑minute bars into a single synthetic bar.

        Parameters
        ----------
        one_minute_bars : list
            Sequence of Alpaca bar objects having attributes:
            `symbol, open, high, low, close, volume, trade_count, vwap, timestamp`.

        Returns
        -------
        pandas.DataFrame
            Single‑row DataFrame indexed by `timestamp` with OHLCV, trade_count, vwap.

        Notes
        -----
        The aggregator computes:
        - open  : first bar’s open
        - high  : max(high)
        - low   : min(low)
        - close : last bar’s close
        - volume: sum(volume)
        - vwap  : volume‑weighted average of sub‑bar vwap values when volume > 0
        """
        bar = {
            "symbol": one_minute_bars[0].symbol,
            "open": one_minute_bars[0].open,
            "high": max(b.high for b in one_minute_bars),
            "low": min(b.low for b in one_minute_bars),
            "close": one_minute_bars[-1].close,
            "volume": sum(b.volume for b in one_minute_bars),
            "trade_count": sum(b.trade_count for b in one_minute_bars),
            "vwap": (
                sum(b.vwap * b.volume for b in one_minute_bars) / sum(b.volume for b in one_minute_bars)
                if sum(b.volume for b in one_minute_bars) > 0
                else 0.0
            ),
            "timestamp": one_minute_bars[-1].timestamp,
        }
        df = pd.DataFrame([bar])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
        print(df) # print the new 3 minute bar
        return df

    async def _update_history(self, new_bar_df: pd.DataFrame) -> pd.DataFrame:
        """Append a new aggregated bar and recompute indicators.

        Parameters
        ----------
        new_bar_df : pandas.DataFrame
            Single‑row DataFrame indexed by `timestamp` containing the aggregated bar.

        Returns
        -------
        pandas.DataFrame
            Updated historical buffer (with indicators) including the appended bar.
        """
        # 1. Concatenate new bar
        if self.historical_df is None:
            self.historical_df = new_bar_df
        else:
            self.historical_df = pd.concat([self.historical_df, new_bar_df])

        # 2. Cap historical buffer to 1,000 rows
        if len(self.historical_df) > 1000:
            self.historical_df = self.historical_df.iloc[-1000:]

        # 3. Calculate indicators incrementally using trailing lookback slice
        lookback = 300
        if len(self.historical_df) <= lookback:
            self.historical_df = self.add_indicators(
                self.historical_df,
                donchian_length=self.cfg.donchian_length,
                atr_period=self.cfg.atr_period,
                rsi_period=self.cfg.rsi_period,
            )
        else:
            # Slice only OHLCV columns for lookback
            slice_df = self.historical_df.tail(lookback)[["open", "high", "low", "close", "volume"]].copy()
            slice_df = self.add_indicators(
                slice_df,
                donchian_length=self.cfg.donchian_length,
                atr_period=self.cfg.atr_period,
                rsi_period=self.cfg.rsi_period,
            )
            # Update indicator columns for the newest row only
            latest_idx = self.historical_df.index[-1]
            indicator_cols = [
                "DC_Upper",
                "ATR",
                "RSI",
                "ADX_14",
                "Vol_SMA_20",
                "ATR_Percentile",
            ]
            for col in indicator_cols:
                if col in slice_df.columns:
                    self.historical_df.loc[latest_idx, col] = slice_df.loc[latest_idx, col]

        print(self.historical_df.tail(5)) # print new historical df with indicators
        return self.historical_df

    async def _stream(self) -> None:
        """Subscribe to live bars and trade updates, aggregate, and trade.

        Streaming Model
        ---------------
        - Subscribes to 1‑minute crypto bars for `self.cfg.symbol`.
        - Buffers bars until `bar_agg_minutes` are collected; then aggregates and
          re‑runs `trade_logic`.
        - Runs both Alpaca stream clients in background threads to sidestep nested
          event loop constraints.
        - On shutdown, stops both streams gracefully.

        Error Handling
        --------------
        Any exceptions raised by stream `.run()` are surfaced and cause shutdown.
        """
        assert self.crypto_stream is not None and self.trade_stream is not None

        live_buffer = []
        bar_min = self.cfg.bar_agg_minutes
        trade_updates = []

        async def trade_updates_handler(data):
            print(f"[stream] trade update: {data}")
            trade_updates.append(data)

        async def bar_handler(data):
            live_buffer.append(data)
            if len(live_buffer) >= bar_min:
                batch = live_buffer[:bar_min]
                del live_buffer[:bar_min]
                new_bar = await self._aggregate_bars(batch)
                hist = await self._update_history(new_bar)
                await self.trade_logic(hist)

        # subscribe before running
        self.crypto_stream.subscribe_bars(bar_handler, self.cfg.symbol)
        self.trade_stream.subscribe_trade_updates(trade_updates_handler)

        loop = asyncio.get_running_loop()

        # IMPORTANT: run Alpaca .run() in background threads (they call asyncio.run internally)
        crypto_future = loop.run_in_executor(None, self.crypto_stream.run)
        trade_future  = loop.run_in_executor(None, self.trade_stream.run)

        try:
            # wait until one fails/exits
            done, pending = await asyncio.wait(
                {crypto_future, trade_future}, return_when=asyncio.FIRST_EXCEPTION
            )
            # surface exceptions if any
            for f in done:
                exc = f.exception()
                if exc:
                    raise exc
        finally:
            with suppress(Exception):
                self.crypto_stream.stop()
            with suppress(Exception):
                self.trade_stream.stop()
            # give threads a moment to wind down
            await asyncio.sleep(0.2)

    # ---------- Orchestration ----------

    async def run(self) -> None:
        """Prime history/indicators, then start streaming and trading.

        Steps
        -----
        1) Instantiate stream clients.
        2) Fetch `history_days_back` of bars with `history_timeframe` and compute indicators.
        3) Enter streaming loop (`_stream`) that aggregates bars and invokes `trade_logic`.
        4) On exit/interrupt, persist CSV logs (if enabled) and stop streams.

        Notes
        -----
        - Parquet analytics are written incrementally during trading events.
        - JSON logs are continuously emitted to stdout for platform aggregation.
        """
        print("____ Beginning Trading Program ____")
        self.crypto_stream = CryptoDataStream(self.api_key, self.api_secret)
        self.trade_stream = TradingStream(self.api_key, self.api_secret, paper=self.cfg.paper, url_override=self.cfg.trade_api_wss)

        # Prime history
        self.historical_df = self.get_historical_bars(
            self.cfg.symbol,
            timeframe=self.cfg.history_timeframe,
            days_back=self.cfg.history_days_back,
        )
        self.historical_df = self.add_indicators(
            self.historical_df,
            donchian_length=self.cfg.donchian_length,
            atr_period=self.cfg.atr_period,
            rsi_period=self.cfg.rsi_period,
        )

        try:
            await self._stream()
        except KeyboardInterrupt:
            LOG.warning("shutdown_requested")
        finally:
            # persist logs
            if self.cfg.enable_csv_logs:
                self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
                self.stop_change_log_df.to_csv(self.cfg.stop_change_log_path, index=False)
                self.equity_log_df.to_csv(self.cfg.equity_log_path, index=False)
                LOG.info("[run] Logs saved to csv. Stream stopped.")
            try:
                # Flush Parquet sink buffers on shutdown
                self.sink.close()   # <— flush any remaining buffers
                LOG.info("parquet_sink_closed")
            except Exception as e:
                LOG.error("parquet_close_error", extra={"message": str(e)})


if __name__ == "__main__":
    # Example startup
    cfg = TradingBotConfig(
        symbol="XRP/USD",
        symbol_alt="XRPUSD",
        paper=True,
        risk_percentage=0.001,
        donchian_length=20,
        stop_multiplier=15.0,
        bar_agg_minutes=15,
        history_timeframe=TimeFrame(amount=15, unit=TimeFrameUnit.Minute),
        history_days_back=365,
        logs_dir="./logs",
        analytics_uri=os.getenv("LOCAL_ANALYTICS_URI")
    )

    bot = TradingBot(config=cfg)
    asyncio.run(bot.run())
