"""
backtest_alpaca_crypto_bot.py
=============================

Backtesting engine for the Alpaca Crypto Trading Bot.

This module implements a class-based backtester (`Backtester`) that
simulates trades using the same **Donchian Channel Breakout with trailing
stop-loss strategy** defined in the live trading bot
(:mod:`alpaca_crypto_bot.trading_bot`). By sharing indicator calculations
directly with the live bot via :meth:`TradingBot.add_indicators`, the
backtester ensures parity between simulated and production behavior.

The backtester is designed to run on historical OHLCV data (bars) and
produces structured outputs:

* **Trade log** – A DataFrame of simulated BUY/SELL actions with
  timestamps, prices, quantities, stops, and equity values.
* **Equity curve** – A time series DataFrame showing realized equity
  evolution throughout the test period.
* **Summary metrics** – Aggregated statistics such as total return,
  max drawdown, number of trades, win rate, and realized PnL.

To facilitate production-quality experimentation and analytics, the
backtester integrates:

* **Structured logging** via :mod:`alpaca_crypto_bot.logging_setup.LOG`
  for consistent, queryable log events.
* **ParquetSink** for efficient persistence of trades, equity curves,
  and metrics to Parquet format (optionally local disk or cloud
  object storage).

Typical Usage
-------------

.. code-block:: python

    import pandas as pd
    from alpaca_crypto_bot.trading_bot import TradingBot, TradingBotConfig
    from alpaca_crypto_bot.backtest_alpaca_crypto_bot import Backtester, BacktestConfig

    # 1. Fetch historical bars via the live TradingBot
    cfg_live = TradingBotConfig(symbol="XRP/USD")
    bot = TradingBot(config=cfg_live)
    df = bot.get_historical_bars(cfg_live.symbol, cfg_live.history_timeframe, days_back=365)

    # 2. Configure the backtester (choose ONE sizing method)
    bt_cfg = BacktestConfig(
        donchian_length=20,
        atr_period=14,
        rsi_period=14,
        stop_multiplier=15.0,
        risk_percentage=0.10,       # risk 10% of equity per trade
        # fixed_trade_size_usd=500.0,  # alternative sizing
        require_rsi=True,
        analytics_uri="./analytics"   # Parquet output location
    )

    # 3. Run the backtest
    backtester = Backtester(data=df, initial_equity=1000.0, config=bt_cfg)
    result = backtester.run()

    # 4. Inspect results
    print(result.summary)
    print(result.trades.tail())
    print(result.equity_curve.tail())

Contents
--------

- :class:`BacktestConfig` – Parameterization of indicator periods, sizing
  rules, and logging/analytics targets.
- :class:`BacktestResult` – Container for backtest outputs
  (trades, equity curve, summary metrics).
- :class:`Position` – Lightweight representation of a single open trade.
- :class:`Backtester` – Core engine that runs the simulation loop,
  applies SMA/ATR/RSI logic, updates trailing stops, logs trades,
  and generates metrics.

Notes
-----

- The backtester assumes **one active position at a time** (no pyramiding).
- Indicators are recalculated once at initialization (not updated per bar).
- For production, logs and results can be written to Parquet for
  downstream analytics pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timezone
import os

import numpy as np
import pandas as pd

# Reuse indicator calculations from the live bot
# Expecting package layout:
# src/
#   alpaca_crypto_bot/
#       __init__.py -> exports TradingBot, TradingBotConfig
#       trading_bot.py
from alpaca_crypto_bot import TradingBot
from alpaca_crypto_bot.parquet_sink import SafeBufferedParquetSink, BufferedParquetSinkConfig
from alpaca_crypto_bot.logging_setup import LOG


# ---------- Configs & Results ----------

@dataclass
class BacktestConfig:
    """Configuration for running an SMA/ATR/RSI backtest.

    This dataclass encapsulates all user-defined parameters required to
    run a backtest using the :class:`Backtester`. It defines which indicators
    to compute, how risk and position sizing are handled, and optional
    filters (such as an RSI constraint). It ensures that backtests remain
    reproducible and configurable without hard-coding parameters.

    Attributes:
        donchian_length (int):
            Lookback window for the Donchian Channel upper band.
            Default is ``20``.

        atr_period (int):
            Number of bars used to compute the Average True Range (ATR).
            ATR is used for volatility-based stop placement. Default = ``14``.

        rsi_period (int):
            Number of bars used to compute the Relative Strength Index (RSI).
            RSI is used as a momentum filter (optional). Default = ``14``.

        stop_multiplier (float):
            Multiplier applied to ATR when calculating the trailing stop level.
            E.g., with ``stop_multiplier=15.0`` and ATR=0.05, stop = entry − 0.75.
            Default = ``15.0``.

        risk_percentage (Optional[float]):
            If set, determines position sizing dynamically: 
            position notional = ``realized_equity * risk_percentage``.
            Must be in range ``(0, 1]``. Mutually exclusive with
            ``fixed_trade_size_usd``.

        fixed_trade_size_usd (Optional[float]):
            If set, allocates a constant notional amount per trade in USD.
            Must be positive. Mutually exclusive with ``risk_percentage``.

        require_rsi (bool):
            Whether to enforce an RSI filter on entries.
            If ``True``, only enter if RSI > 50. Default = ``True``.

        analytics_uri (str):
            Target location for analytics artifacts (e.g., Parquet logs).
            Can be a local folder path (default: ``"./analytics"``) or a
            remote URI (e.g., S3 bucket path).

    Methods:
        validate():
            Ensures the configuration is valid by checking that exactly
            one sizing method is chosen (risk_percentage OR fixed_trade_size_usd),
            and that all numeric values are within acceptable ranges.

    Example:
        >>> cfg = BacktestConfig(
        ...     donchian_length=20,
        ...     atr_period=14,
        ...     rsi_period=14,
        ...     stop_multiplier=12.0,
        ...     risk_percentage=0.05,      # risk 5% per trade
        ...     require_rsi=True,
        ...     analytics_uri="./bt_logs"
        ... )
        >>> cfg.validate()
    """

    # Indicator configuration
    donchian_length: int = 20  # Donchian Channel lookback window
    atr_period: int = 14
    rsi_period: int = 14

    # Risk management
    stop_multiplier: float = 15.0
    risk_percentage: Optional[float] = None
    fixed_trade_size_usd: Optional[float] = None

    # Entry filter
    require_rsi: bool = True
    require_adx: bool = True          # If True, only enter if ADX > adx_threshold
    adx_threshold: float = 25.0       # ADX floor for entry (ignored if require_adx=False)
    require_volume: bool = True       # If True, only enter if volume > vol_surge_factor × Vol_SMA_20
    vol_surge_factor: float = 1.5     # Volume surge multiplier
    cooldown_bars: int = 20           # Bars to wait after stop-out before allowing re-entry
    max_drawdown_limit: float = 0.20  # global peak-to-trough drawdown threshold
    max_drawdown_24h_limit: float = 0.10  # rolling 24h drawdown threshold

    # Analytics/logging
    analytics_uri: str = "./analytics"
    parquet_naming: str = "timestamp_counter"
    clear_analytics: bool = True

    def validate(self) -> None:
        """Validate the configuration settings.

        Raises:
            ValueError: If both sizing methods are set, or none are set.
            ValueError: If ``risk_percentage`` is not in (0, 1].
            ValueError: If ``fixed_trade_size_usd`` is not strictly positive.

        Notes:
            - Exactly one of ``risk_percentage`` or ``fixed_trade_size_usd``
              must be provided.
            - This method should be called before starting a backtest
              to avoid runtime sizing errors.
        """
        # Ensure exactly one sizing method is chosen
        using = sum(x is not None for x in (self.risk_percentage, self.fixed_trade_size_usd))
        if using != 1:
            raise ValueError(
                "Choose exactly one sizing method: set either `risk_percentage` or `fixed_trade_size_usd`."
            )

        # Validate risk percentage
        if self.risk_percentage is not None and not (0.0 < self.risk_percentage <= 1.0):
            raise ValueError("risk_percentage must be in (0, 1].")

        # Validate fixed trade size
        if self.fixed_trade_size_usd is not None and self.fixed_trade_size_usd <= 0:
            raise ValueError("fixed_trade_size_usd must be > 0.")    



@dataclass
class BacktestResult:
    """Container for backtest outputs.

    This dataclass serves as a structured return type for the backtester.
    It bundles all key artifacts of a completed backtest into one object,
    making it easy to inspect trade history, analyze equity performance,
    and review summary metrics.

    Attributes:
        trades (pd.DataFrame):
            A tabular ledger of all simulated trade events during the
            backtest. Each row typically represents a BUY (entry) or
            SELL (exit) action, with columns such as:
                - ``action`` (str): "BUY" or "SELL".
                - ``timestamp`` (pd.Timestamp): Time of the trade.
                - ``price`` (float): Execution price.
                - ``quantity`` (float): Number of units traded.
                - ``stop`` (float): Stop-loss value at trade time.
                - ``realized_equity`` (float): Equity after realizing PnL.
                - ``available_equity`` (float): Remaining deployable equity.

        equity_curve (pd.DataFrame):
            A time series of realized equity values across the simulation.
            Typically indexed by timestamp, with a single column:
                - ``equity`` (float): The account's realized equity at each bar.

        summary (Dict[str, Any]):
            High-level performance metrics summarizing the backtest, often
            generated by :meth:`Backtester._summarize`. Keys usually include:
                - ``initial_equity`` (float): Starting account equity.
                - ``final_equity`` (float): Ending realized equity.
                - ``return_pct`` (float): Total return percentage.
                - ``max_drawdown_pct`` (float): Maximum drawdown as a fraction.
                - ``num_trades`` (int): Count of completed exits.
                - ``win_rate`` (float): Fraction of trades with positive PnL.
                - ``total_realized_pnl`` (float): Aggregate PnL across trades.

    Example:
        >>> result = backtester.run()
        >>> print(result.summary["final_equity"])
        127.54
        >>> print(result.trades.head())
        >>> result.equity_curve.plot()

    Notes:
        - This container is immutable by convention; it should be treated
          as the final record of a backtest run.
        - Both ``trades`` and ``equity_curve`` can be exported to Parquet,
          CSV, or visualized for reporting.
    """

    # Tabular ledger of all simulated trades (BUY/SELL fills).
    trades: pd.DataFrame

    # Time series of realized equity (indexed by timestamp).
    equity_curve: pd.DataFrame

    # Dictionary of summary performance metrics.
    summary: Dict[str, Any]



# ---------- Core Backtester ----------

@dataclass
class Position:
    """Represents a single open trading position in the backtester.

    This dataclass is a lightweight container that holds the essential
    state of an active trade. It mirrors the minimum information needed
    to evaluate trailing stops, calculate profit/loss (PnL), and manage
    entries/exits consistently with the live trading bot.

    Attributes:
        entry_price (float):
            The price at which the position was opened (fill price of BUY).
            Used to calculate unrealized and realized PnL.

        stop (float):
            The active stop-loss level for this position. Initially set
            when the trade is opened (e.g., ``entry_price − stop_multiplier × ATR``),
            and updated over time as the trailing stop is raised.

        quantity (float):
            The number of units/contracts purchased. This is derived from
            the notional allocation (either a percentage of equity or a
            fixed trade size) divided by the entry price.

        entry_timestamp (pd.Timestamp):
            The exact timestamp when the trade was opened. Used for
            backtest logging and to pair entries with exits.

    Example:
        >>> pos = Position(entry_price=2.15, stop=1.90, quantity=100.0,
        ...                entry_timestamp=pd.Timestamp("2024-01-05 09:15:00", tz="UTC"))
        >>> print(pos.entry_price, pos.stop)
        2.15 1.90

    Notes:
        - The backtester assumes only **one active position at a time**,
          so this class does not track multiple lots.
        - The ``stop`` attribute should only move **upward** during the
          life of a trade (trailing stop logic).
    """

    # Price at which the position was entered (used for PnL calc).
    entry_price: float

    # Current stop-loss level protecting this position (may trail upward).
    stop: float

    # Quantity of the asset held in this position.
    quantity: float

    # Timestamp when the position was opened.
    entry_timestamp: pd.Timestamp



class Backtester:
    """
    Class-based backtester that mirrors the live bot's SMA/ATR/RSI logic
    with an ATR-based trailing stop.

    The backtester ensures that historical simulations produce results
    consistent with live trading by reusing the same indicator calculations
    (via :meth:`TradingBot.add_indicators`) and the same entry/exit rules.
    """

    def __init__(self, data: pd.DataFrame, initial_equity: float, config: BacktestConfig) -> None:
        """Initialize the backtest engine.

        Sets up all runtime state (data, equity tracking, logging sink)
        and validates that the input dataset meets the minimum requirements.

        Args:
            data (pd.DataFrame):
                Historical OHLCV dataset indexed by a ``DatetimeIndex``.
                Must include the following columns at minimum:
                  - ``open`` (float): Opening price of each bar.
                  - ``high`` (float): High price of each bar.
                  - ``low`` (float): Low price of each bar.
                  - ``close`` (float): Closing price of each bar.
                  - ``volume`` (float, optional): Trade volume per bar.
                Indicators (SMA, ATR, RSI) will be added automatically if
                missing, ensuring parity with the live bot.

            initial_equity (float):
                Starting realized account equity for the backtest.
                Used to seed both ``realized_equity`` (PnL-adjusted balance)
                and ``available_equity`` (deployable capital after reserving
                notional for open trades).

            config (BacktestConfig):
                User-supplied configuration controlling indicator parameters,
                stop-loss rules, position sizing, and analytics output.

        Raises:
            ValueError:
                If ``data`` is not indexed by a ``DatetimeIndex``.
            ValueError:
                If any of the required OHLC columns are missing.

        Side Effects:
            - A :class:`ParquetSink` is instantiated for analytics/logging,
              using ``config.analytics_uri`` as the base storage location.
            - A startup log entry is emitted via ``LOG.info`` summarizing
              the chosen parameters (SMA periods, ATR, RSI, stop multiplier,
              sizing method, and initial equity).

        Notes:
            - All mutable runtime state is initialized here:
                - ``realized_equity``: Equity after PnL is realized.
                - ``available_equity``: Equity available for new positions
                  (reduced when a position is entered).
                - ``position``: Active :class:`Position` (or ``None``).
                - ``_trades``: Internal ledger of executed trades (dicts).
                - ``_equity_curve``: Snapshots of equity over time.
            - The constructor operates on a **copy** of ``data`` to prevent
              in-place mutation of caller-provided DataFrames.
        """
        self.cfg = config
        self.cfg.validate()

        # Ensure data index is datetime-based
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("`data` must be indexed by a DatetimeIndex.")

        # Ensure all required OHLC columns are present
        needed_cols = {"open", "high", "low", "close"}
        if not needed_cols.issubset(set(data.columns)):
            missing = needed_cols - set(data.columns)
            raise ValueError(f"`data` missing required OHLC columns: {missing}")

        # Work on a copy to avoid modifying the caller's data in place
        self.data = data.copy()

        # Resolve symbol from data or default to UNKNOWN
        self.symbol = "UNKNOWN"
        if "symbol" in self.data.columns:
            self.symbol = str(self.data["symbol"].iloc[0])

        # Add indicators if they are missing, ensuring consistency with live bot
        indicator_cols = ["DC_Upper", "ATR", "RSI", "ADX_14", "Vol_SMA_20", "ATR_Percentile"]
        if not set(indicator_cols).issubset(self.data.columns):
            self.data = TradingBot.add_indicators(
                self.data,
                donchian_length=self.cfg.donchian_length,
                atr_period=self.cfg.atr_period,
                rsi_period=self.cfg.rsi_period,
            )

        # Runtime equity state
        self.initial_equity: float = float(initial_equity)
        self.realized_equity: float = float(initial_equity)   # Realized balance
        self.available_equity: float = float(initial_equity)  # Deployable after reserving notional
        self.position: Optional[Position] = None              # Active trade position (None if flat)
        self._cooldown_remaining: int = 0                  # Bars until re-entry allowed after stop-out

        # Phase 2 Take Profit / Peak Equity / Circuit Breaker states
        self._tp1_triggered: bool = False
        self._tp2_triggered: bool = False
        self._entry_price: float = 0.0
        self._initial_qty: float = 0.0
        self._initial_stop: float = 0.0
        self._peak_equity: float = 0.0
        self._equity_history_24h: List[Tuple[pd.Timestamp, float]] = []
        self._circuit_breaker_triggered: bool = False

        # Internal logs (lists → DataFrames at end of run to avoid concat warnings)
        self._trades: List[Dict[str, Any]] = []               # List of trade dicts
        self._equity_curve: List[Tuple[pd.Timestamp, float]] = []  # Equity snapshots

        # Clear existing backtest analytics for the symbol if configured
        if self.cfg.clear_analytics and self.cfg.analytics_uri:
            import shutil
            sanitized_symbol = self.symbol.replace("/", "_")
            for dataset in ["bt_trades", "bt_equity"]:
                target_dir = os.path.join(self.cfg.analytics_uri, dataset, f"symbol={sanitized_symbol}")
                if os.path.isdir(target_dir):
                    try:
                        shutil.rmtree(target_dir)
                        LOG.info("bt_clear_analytics", extra={"dataset": dataset, "symbol": self.symbol, "directory": target_dir})
                    except Exception as e:
                        LOG.warning("bt_clear_analytics_error", extra={"directory": target_dir, "error_msg": str(e)})

        # Buffered Parquet sink for backtest analytics
        self.sink = SafeBufferedParquetSink(
                BufferedParquetSinkConfig(
                    base_uri=self.cfg.analytics_uri,
                    make_dirs=True,
                    partition_by_hour=False,
                    compression=os.getenv("PARQUET_COMPRESSION", "zstd"),
                    flush_every_n=int(os.getenv("PARQUET_FLUSH_EVERY_N", "500")),
                    flush_every_seconds=int(os.getenv("PARQUET_FLUSH_EVERY_SECONDS", "3600")),
                    max_buffer_bytes=int(os.getenv("PARQUET_MAX_BUFFER_BYTES", str(8 * 1024 * 1024))),
                    retries=int(os.getenv("PARQUET_RETRIES", "3")),
                    backoff_seconds=float(os.getenv("PARQUET_BACKOFF_SECONDS", "0.75")),
                    start_background_flusher=True,
                    file_naming=self.cfg.parquet_naming,
                )
            )
        LOG.info("bt_parquet_sink_ready", extra={"base_uri": os.getenv("ANALYTICS_URI", "./analytics")})

        # Emit startup log summarizing configuration
        LOG.info(
            "bt_startup",
            extra={
                "donchian_length": self.cfg.donchian_length,
                "atr_period": self.cfg.atr_period,
                "rsi_period": self.cfg.rsi_period,
                "stop_multiplier": self.cfg.stop_multiplier,
                "sizing": ("risk_pct" if self.cfg.risk_percentage is not None else "fixed"),
                "initial_equity": self.initial_equity,
            },
        )


    # ----- Risk sizing -----

    def _notional_for_entry(self, price: float) -> float:
        """Compute the notional (USD) to allocate for a new entry.

        The sizing method is chosen via :class:`BacktestConfig`:

        - If `risk_percentage` is set, notional = `realized_equity * risk_percentage`.
        - Otherwise, `fixed_trade_size_usd` is used verbatim.

        Args:
            price (float): Current instrument price. (Not used directly, but
                part of the signature for parity with potential future sizing
                models that may use price.)

        Returns:
            float: Notional amount in USD for the next trade.

        Notes:
            - This function does **not** clamp to available equity; it follows
              the configured policy and the caller is responsible for any
              further checks.
            - Using realized equity (not mark-to-market) keeps backtests
              deterministic across runs.
        """
        if self.cfg.risk_percentage is not None:
            return self.realized_equity * self.cfg.risk_percentage
        # else fixed
        return self.cfg.fixed_trade_size_usd  # type: ignore[return-value]


    # ----- Entry/Exit conditions -----

    def _entry_signal(self, i: int) -> bool:
        """Determine whether the strategy should enter long at bar ``i``.

        Conditions:
            1. Indicators at bar ``i`` are non-NaN (DC_Upper, ATR, RSI).
            2. Donchian breakout: ``close[i] > DC_Upper[i-1]`` (price exceeds prior bar's upper channel).
            3. (Optional) RSI filter: ``RSI > 50`` if `require_rsi=True`.
            4. (Optional) ADX filter: ``ADX > threshold`` if `require_adx=True`.
            5. (Optional) Volume filter: ``volume > factor * Vol_SMA_20`` if `require_volume=True`.

        Args:
            i (int): Row index into ``self.data``.

        Returns:
            bool: ``True`` if the entry criteria are satisfied, else ``False``.
        """
        row = self.data.iloc[i]
        # Avoid NaNs during warmup
        if pd.isna(row.get("DC_Upper", np.nan)) or pd.isna(row["RSI"]) or pd.isna(row["ATR"]):
            return False

        # Gate 1: Donchian Channel breakout — current close exceeds prior bar's upper band
        if i < 1:
            return False
        dc_upper_prev = self.data["DC_Upper"].iloc[i - 1]
        if pd.isna(dc_upper_prev):
            return False
        breakout_ok = row["close"] > dc_upper_prev

        # RSI momentum filter
        rsi_ok = (row["RSI"] > 50) if self.cfg.require_rsi else True

        # ADX trend-strength filter
        adx = row.get("ADX_14", np.nan)
        adx_ok = (not self.cfg.require_adx) or (not pd.isna(adx) and adx > self.cfg.adx_threshold)

        # Volume surge confirmation filter
        vol = row.get("volume", np.nan)
        vol_sma = row.get("Vol_SMA_20", np.nan)
        vol_ok = (
            (not self.cfg.require_volume)
            or (not pd.isna(vol) and not pd.isna(vol_sma) and vol_sma > 0 and vol > self.cfg.vol_surge_factor * vol_sma)
        )

        return breakout_ok and rsi_ok and adx_ok and vol_ok


    def _update_trailing_stop(self, price: float, atr: float) -> None:
        """Raise the trailing stop when price advances.

        The trailing stop level is recomputed as:
        ``candidate_stop = price - (stop_multiplier * ATR)``.
        If the candidate is **higher** than the current stop, the stop is
        promoted to the candidate. Trailing stops never move down.

        Args:
            price (float): Latest close (or chosen reference price).
            atr (float): Current ATR value corresponding to the bar.

        Raises:
            AssertionError: If no position is currently open.

        Notes:
            - This mirrors the live trading bot's logic so backtests and live
              behavior stay aligned.
            - Only modifies the stop when it improves (ratchets upward).
        """
        assert self.position is not None
        new_stop = price - (self.cfg.stop_multiplier * atr)
        if new_stop > self.position.stop:
            self.position.stop = new_stop


    # ----- Logging helpers -----

    def _log_trade(self, action: str, ts: pd.Timestamp, price: float, qty: float, stop: Optional[float]) -> None:
        """Record a simulated trade fill during backtesting.

        Captures a backtest trade event (BUY/SELL), stores it in the in-memory
        trade ledger, emits a structured log for observability, and persists a
        single-row Parquet record for offline analytics.

        Workflow:
          1) Build a normalized record (action, timestamp, price, quantity, stop,
             realized_equity, available_equity).
          2) Append to the in-memory list `_trades`. This list will be converted to
             a DataFrame in :meth:`run` for reporting and metrics.
          3) Emit a structured INFO log (`bt_trade_event`) so the event appears in
             stdout logs in CI/Render.
          4) Attempt to write a row into the Parquet dataset `bt_trades`. Errors in
             analytics persistence are logged but do **not** stop the backtest.

        Args:
            action (str): "BUY" for entries or "SELL" for exits.
            ts (pd.Timestamp): Event timestamp (bar time). Normalized to pandas
                `Timestamp` and converted to a native `datetime` for Parquet.
            price (float): Fill price used for the event.
            qty (float): Filled quantity in units of the instrument.
            stop (Optional[float]): Trailing stop level associated with the trade,
                if applicable. `None` for entries that don’t set/emit a stop.

        Side Effects:
            - Updates internal `_trades` buffer.
            - Emits a structured `bt_trade_event` log.
            - Writes one row to the `bt_trades` Parquet dataset.
            - Logs (but swallows) Parquet write errors.

        Example:
            >>> self._log_trade("BUY", ts, 2.15, 100.0, 1.90)
        """
        # Build canonical record to keep schema stable across logs and Parquet
        rec = {
            "action": action,
            "timestamp": pd.to_datetime(ts),                     # keep tz if present
            "price": price,
            "quantity": qty,
            "stop": (stop if stop is not None else np.nan),
            "realized_equity": self.realized_equity,
            "available_equity": self.available_equity,
        }

        # Emit structured log for quick visibility in stdout (Render/CI)
        LOG.info("bt_trade_event", extra={
            "action": rec["action"],
            "price": float(rec["price"]),
            "quantity": float(rec["quantity"]),
            "stop": (None if np.isnan(rec["stop"]) else float(rec["stop"])),
            "realized_equity": float(rec["realized_equity"]),
            "available_equity": float(rec["available_equity"]),
        })

        # Persist one row into Parquet (append-only, date-partitioned)
        try:
            self.sink.write(
                "bt_trades",
                {
                    "action": rec["action"],
                    "price": rec["price"],
                    "quantity": rec["quantity"],
                    "stop": (None if np.isnan(rec["stop"]) else rec["stop"]),
                    "realized_equity": rec["realized_equity"],
                    "available_equity": rec["available_equity"],
                },
                rec["timestamp"].to_pydatetime(),  # Parquet sink expects native datetime
                self.symbol,
            )
        except Exception as e:
            # Never crash a backtest on analytics persistence
            LOG.error("parquet_write_error", extra={"dataset": "bt_trades", "error_msg": str(e)})

        # Keep the raw event for the final trades DataFrame (returned in BacktestResult)
        self._trades.append(rec)


    def _log_equity_point(self, ts: pd.Timestamp) -> None:
        """Record an equity snapshot during backtesting.

        This method captures the current realized equity at a given timestamp,
        appends it to the in-memory equity curve, and logs it for both
        monitoring (via structured logging) and offline analytics (via Parquet).
        
        Ensures at most one snapshot per bar by de-duplicating on the bar's
        timestamp. This guards against accidental multiple calls within a
        single step while preserving logging and Parquet persistence.

        The flow is:
          1. Convert the provided timestamp into a pandas‐aware datetime object.
          2. Append a `(timestamp, equity)` tuple to the `_equity_curve` list,
             which will later be assembled into a full equity curve DataFrame.
          3. Emit a structured `INFO` log with the current equity value. This
             makes it visible in stdout logs (and thus Render/production logs).
          4. Attempt to persist the snapshot to the Parquet sink for long-term
             analytics. If the write fails (e.g., due to filesystem or S3 issues),
             the exception is caught and an error log is emitted without stopping
             the backtest.

        Args:
            ts (pd.Timestamp):
                The timestamp of the equity snapshot (usually the index of the
                bar being processed). Will be normalized into a timezone-aware
                pandas `Timestamp` before logging and persistence.

        Side Effects:
            - Updates the `_equity_curve` in-memory list with a new point.
            - Writes a structured INFO log event (`bt_equity_snapshot`).
            - Persists equity snapshot to the Parquet sink (`bt_equity` dataset).
            - Emits an ERROR log if Parquet persistence fails.

        Example:
            >>> backtester._log_equity_point(pd.Timestamp("2025-01-01 12:00", tz="UTC"))
            # Logs: bt_equity_snapshot with {"equity": 10000.0}
            # Appends (Timestamp('2025-01-01 12:00:00+0000', tz='UTC'), 10000.0) to equity curve
        """
        norm_ts = pd.to_datetime(ts)
        
        # --- De-dupe: only append if this bar hasn't been logged yet ---
        if self._equity_curve and self._equity_curve[-1][0] == norm_ts:
            # Still write logs/analytics for observability, but skip in-memory append
            # Structured log for monitoring
            LOG.info("bt_equity_snapshot_dupe", extra={"equity": float(self.realized_equity)})
            try:
                self.sink.write(
                    "bt_equity",
                    {"equity": self.realized_equity, "dupe": True},
                    norm_ts.to_pydatetime(),
                    self.symbol,
                )
            except Exception as e:
                LOG.error("parquet_write_error", extra={"dataset": "bt_equity", "error_msg": str(e)})
            return
        
        # Normal path: append one point for this bar
        # Append equity snapshot in memory for later DataFrame construction
        self._equity_curve.append((norm_ts, float(self.realized_equity)))
        LOG.info("bt_equity_snapshot", extra={"equity": float(self.realized_equity)})
        
        # Persist to Parquet analytics store (bt_equity dataset)
        try:
            self.sink.write(
                "bt_equity",
                {"equity": self.realized_equity, "dupe": False},
                norm_ts.to_pydatetime(),
                self.symbol,
            )
        except Exception as e:
            # Do not crash the backtest; log the error for investigation
            LOG.error("parquet_write_error", extra={"dataset": "bt_equity", "error_msg": str(e)})
        


    # ----- Backtest step -----

    def _step(self, i: int) -> None:
        """Process a single backtest iteration (one bar).

        This method advances the backtest by one bar (row) in the historical
        DataFrame. It encapsulates both **entry** and **exit/management**
        logic for the SMA/ATR/RSI trading strategy:

        - **Entry**: If there is no open position and no stop is active,
          it checks whether the short > medium > long SMA condition holds,
          and (optionally) whether RSI > 50. If so, it opens a new long
          position sized according to the configured risk model
          (either `risk_percentage` of equity or `fixed_trade_size_usd`).

        - **Stop placement**: On entry, it sets an initial stop loss at
          `entry_price - stop_multiplier * ATR`.

        - **Trailing stop update**: If already in a position, the stop
          is trailed upward when a new bar’s close minus ATR multiple
          exceeds the previous stop.

        - **Exit**: If the bar’s close falls at or below the trailing stop,
          the position is closed and profit/loss is realized into equity.

        At each step (regardless of action), the current realized equity
        is recorded via `_log_equity_point` to maintain the equity curve.

        Args:
            i (int): Index of the current bar in the historical DataFrame.

        Side Effects:
            - Updates `self.position` (open/close positions).
            - Updates `self.realized_equity` and `self.available_equity`.
            - Appends to `_trades` and `_equity_curve` logs.
            - Writes structured log events and Parquet snapshots
              through `_log_trade` and `_log_equity_point`.

        Example:
            >>> for i in range(len(bt.data)):
            ...     bt._step(i)
            # On a bullish SMA crossover with RSI > 50,
            # a BUY is logged, equity reserved, and stop initialized.
            # On stop-out condition, a SELL is logged and PnL realized.
        """
        ts = self.data.index[i]
        price = float(self.data["close"].iloc[i])
        atr = float(self.data["ATR"].iloc[i])
        rsi = float(self.data["RSI"].iloc[i]) if not pd.isna(self.data["RSI"].iloc[i]) else np.nan

        # === 1) Circuit Breaker Check ===
        if self._circuit_breaker_triggered:
            self._log_equity_point(ts)
            return

        current_equity = self.realized_equity
        if self.position is not None:
            current_equity = self.available_equity + price * self.position.quantity

        if self._peak_equity == 0.0:
            self._peak_equity = current_equity
        else:
            self._peak_equity = max(self._peak_equity, current_equity)

        global_drawdown = (self._peak_equity - current_equity) / self._peak_equity if self._peak_equity > 0 else 0.0
        if global_drawdown > self.cfg.max_drawdown_limit:
            self._circuit_breaker_triggered = True
            if self.position is not None:
                pnl = (price - self.position.entry_price) * self.position.quantity
                self.realized_equity += pnl
                self.available_equity = self.realized_equity
                self._log_trade("SELL_CB", ts, price, self.position.quantity, self.position.stop)
                self.position = None
            self._log_equity_point(ts)
            return

        self._equity_history_24h.append((ts, current_equity))
        cutoff = ts - pd.Timedelta(hours=24)
        self._equity_history_24h = [item for item in self._equity_history_24h if item[0] >= cutoff]
        
        peak_24h = max(item[1] for item in self._equity_history_24h)
        drawdown_24h = (peak_24h - current_equity) / peak_24h if peak_24h > 0 else 0.0
        if drawdown_24h > self.cfg.max_drawdown_24h_limit:
            self._circuit_breaker_triggered = True
            if self.position is not None:
                pnl = (price - self.position.entry_price) * self.position.quantity
                self.realized_equity += pnl
                self.available_equity = self.realized_equity
                self._log_trade("SELL_CB", ts, price, self.position.quantity, self.position.stop)
                self.position = None
            self._log_equity_point(ts)
            return

        # === 2) Entry logic ===
        # If we are flat (no open position), check if we should enter long.
        if self.position is None:
            # Enforce post-stop-out cooldown
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
                self._log_equity_point(ts)
                return

            if self._entry_signal(i):
                # Determine notional amount to allocate (risk_pct * equity OR fixed size).
                notional = self._notional_for_entry(price)
                if notional <= 0:
                    # No available equity → just log equity snapshot and skip.
                    self._log_equity_point(ts)
                    return
                # Calculate position size in units of the asset.
                qty = notional / price

                # Calculate stop_loss based on adaptive ATR stop multiplier at entry
                atr_pct = self.data["ATR_Percentile"].iloc[i]
                if pd.isna(atr_pct):
                    stop_mult = 3.5
                elif atr_pct < 30.0:
                    stop_mult = 2.5
                elif atr_pct <= 70.0:
                    stop_mult = 3.5
                else:
                    stop_mult = 5.0

                stop = price - (stop_mult * atr)
                
                # Open new position and reserve equity.
                self.position = Position(entry_price=price, stop=stop, quantity=qty, entry_timestamp=ts)
                self.available_equity = self.realized_equity - notional

                # Set entry stats for TP tracking
                self._entry_price = price
                self._initial_qty = qty
                self._initial_stop = stop
                self._tp1_triggered = False
                self._tp2_triggered = False

                # Log the trade entry and equity snapshot.
                self._log_trade("BUY", ts, price, qty, stop)
                self._log_equity_point(ts)
                return

            # No entry signal → record equity snapshot and move on.
            self._log_equity_point(ts)
            return

        # === 3) Management logic (already in a position) ===
        # Calculate risk units
        R = self._entry_price - self._initial_stop
        R = max(R, 1e-6)

        # Check take-profit levels
        # TP1: Unrealized PnL >= 1R
        if not self._tp1_triggered and price >= self._entry_price + R:
            qty_to_sell = float(self._initial_qty * 0.33)
            qty_to_sell = round(qty_to_sell, 9)
            qty_to_sell = min(qty_to_sell, self.position.quantity)
            
            pnl_tp1 = (price - self.position.entry_price) * qty_to_sell
            self.realized_equity += pnl_tp1
            self.available_equity += price * qty_to_sell
            
            self.position.quantity -= qty_to_sell
            self.position.stop = self._entry_price
            self._tp1_triggered = True
            
            self._log_trade("SELL_TP1", ts, price, qty_to_sell, self.position.stop)

        # TP2: Unrealized PnL >= 2R
        elif self._tp1_triggered and not self._tp2_triggered and price >= self._entry_price + 2.0 * R:
            qty_to_sell = float(self._initial_qty * 0.33)
            qty_to_sell = round(qty_to_sell, 9)
            qty_to_sell = min(qty_to_sell, self.position.quantity)
            
            pnl_tp2 = (price - self.position.entry_price) * qty_to_sell
            self.realized_equity += pnl_tp2
            self.available_equity += price * qty_to_sell
            
            self.position.quantity -= qty_to_sell
            self._tp2_triggered = True

            # Resume trailing stop calculation
            atr_pct = self.data["ATR_Percentile"].iloc[i]
            if pd.isna(atr_pct):
                stop_mult = 3.5
            elif atr_pct < 30.0:
                stop_mult = 2.5
            elif atr_pct <= 70.0:
                stop_mult = 3.5
            else:
                stop_mult = 5.0
            
            new_stop = price - stop_mult * atr
            self.position.stop = max(self.position.stop, new_stop)
            
            self._log_trade("SELL_TP2", ts, price, qty_to_sell, self.position.stop)

        # Regular Trailing Stop update (only if not locked between TP1 and TP2)
        else:
            if not self._tp1_triggered or self._tp2_triggered:
                atr_pct = self.data["ATR_Percentile"].iloc[i]
                if pd.isna(atr_pct):
                    stop_mult = 3.5
                elif atr_pct < 30.0:
                    stop_mult = 2.5
                elif atr_pct <= 70.0:
                    stop_mult = 3.5
                else:
                    stop_mult = 5.0

                new_stop = price - stop_mult * atr
                if new_stop > self.position.stop:
                    self.position.stop = new_stop

        # Check stop-loss exit condition
        if price <= self.position.stop:
            pnl = (price - self.position.entry_price) * self.position.quantity
            self.realized_equity += pnl
            self.available_equity = self.realized_equity
            
            self._log_trade("SELL", ts, price, self.position.quantity, self.position.stop)
            self.position = None
            self._cooldown_remaining = self.cfg.cooldown_bars
            self._log_equity_point(ts)
            return

        self._log_equity_point(ts)

    # ----- Driver -----

    def run(self) -> BacktestResult:
        """Execute the backtest over the full dataset.

        Iterates from the first to the last bar of ``self.data``, calling
        :meth:`_step` on each index. As it progresses, the method constructs:

        - **Trades ledger**: a list of BUY and SELL events recorded by
          :meth:`_log_trade`, ultimately returned as a DataFrame.
        - **Equity curve**: a time series of realized equity captured by
          :meth:`_log_equity_point`, returned as a DataFrame indexed by
          timestamp.

        After the loop, summary performance metrics are computed by
        :meth:`_summarize` (return, max drawdown, wins/losses, etc.).

        Returns:
            BacktestResult: Container with:
                - ``trades`` (DataFrame): all trade events.
                - ``equity_curve`` (DataFrame): realized equity over time.
                - ``summary`` (dict): key performance metrics.

        Notes:
            - Uses **realized** equity only, which simplifies reproducibility
              and aligns with the original script.
        """
        for i in range(len(self.data)):
            self._step(i)

        trades_df = pd.DataFrame(self._trades)
        eq_df = pd.DataFrame(self._equity_curve, columns=["timestamp", "equity"]).set_index("timestamp")
        summary = self._summarize(trades_df, eq_df)
        
        try:
            # Ensure buffered records are on disk before returning
            self.sink.close()
            LOG.info("bt_parquet_sink_closed")
        except Exception as e:
            LOG.error("bt_parquet_close_error", extra={"error_msg": str(e)})

        return BacktestResult(trades=trades_df, equity_curve=eq_df, summary=summary)


    # ----- Metrics -----

    @staticmethod
    def _max_drawdown(series: pd.Series) -> float:
        """Compute the maximum drawdown of an equity curve.

        The *maximum drawdown* is defined as the largest peak-to-trough
        percentage decline observed in the provided time series.
        It is a key risk metric in backtesting, as it quantifies the worst
        observed loss from a historical peak before a new peak is achieved.

        Args:
            series (pd.Series):
                Time-indexed series of portfolio equity (or cumulative returns).
                Each value should represent the account equity at a given time.

        Returns:
            float:
                The maximum drawdown expressed as a **negative fraction** of the
                peak value. For example, ``-0.25`` corresponds to a 25% loss
                from the highest equity point to the lowest subsequent trough.
                Returns ``0.0`` if the series is empty.

        Example:
            >>> import pandas as pd
            >>> import numpy as np
            >>> values = pd.Series([100, 120, 115, 130, 90, 110])
            >>> Backtester._max_drawdown(values)
            -0.3076923076923077  # ≈ -30.7% maximum drawdown

        Notes:
            - The calculation uses a rolling cumulative maximum to track
              the highest equity value seen so far.
            - The drawdown series is computed as:
              ``drawdown[t] = (equity[t] - cumulative_max[t]) / cumulative_max[t]``.
            - The minimum value of this drawdown series represents the
              maximum drawdown over the entire backtest period.
        """
        # Compute the running maximum of the equity curve at each time step.
        roll_max = series.cummax()

        # Drawdown = (current equity − running max) / running max.
        # This produces a negative fraction (e.g., −0.25 = 25% decline).
        dd = (series - roll_max) / roll_max.replace(0, np.nan)

        # Return the worst drawdown observed, or 0.0 if the series is empty.
        return float(dd.min()) if len(dd) else 0.0


    def _summarize(self, trades: pd.DataFrame, equity: pd.DataFrame) -> Dict[str, Any]:
        """Compute headline performance metrics for the backtest.

        Metrics:
            - ``initial_equity`` / ``final_equity``: start and end realized equity.
            - ``return_pct``: (final / initial) − 1.0, as a fraction.
            - ``max_drawdown_pct``: minimum drawdown of the equity curve.
            - ``num_trades``: number of completed exits (SELL events).
            - ``win_rate``: fraction of trades with positive PnL.
            - ``total_realized_pnl``: sum of (sell_price − buy_price) × qty pairs.

        Pairing logic:
            SELL events are matched to the **most recent unmatched BUY**
            (LIFO stack). This is correct for a single-position strategy.

        Args:
            trades (pd.DataFrame): Ledger of trade events from :meth:`run`.
            equity (pd.DataFrame): Equity curve indexed by timestamp.

        Returns:
            Dict[str, Any]: Summary metrics dictionary.

        Notes:
            - If there are no SELL events, PnL and win rate default to 0.
            - Max drawdown is computed on realized equity only.
        """
        # Count sells as completed trades (any action starting with "SELL")
        n_trades = int(trades["action"].str.startswith("SELL").sum()) if not trades.empty else 0

        # Compute realized PnL per completed trade
        pnl_list: List[float] = []
        if n_trades > 0:
            # Pair each SELL-type action with the last unmatched BUY, keeping track of remaining qty
            stack: List[Dict[str, Any]] = []
            for _, row in trades.iterrows():
                if row["action"] == "BUY":
                    buy_rec = row.to_dict()
                    buy_rec["remaining_qty"] = buy_rec["quantity"]
                    stack.append(buy_rec)
                elif row["action"].startswith("SELL") and stack:
                    sell_qty = row["quantity"]
                    pnl = 0.0
                    while sell_qty > 0 and stack:
                        top = stack[-1]
                        match_qty = min(sell_qty, top["remaining_qty"])
                        pnl += (row["price"] - top["price"]) * match_qty
                        top["remaining_qty"] -= match_qty
                        sell_qty -= match_qty
                        if top["remaining_qty"] <= 1e-9:
                            stack.pop()
                    pnl_list.append(float(pnl))

        wins = sum(1 for x in pnl_list if x > 0)
        losses = sum(1 for x in pnl_list if x <= 0)
        win_rate = (wins / len(pnl_list)) if pnl_list else 0.0
        loss_rate = (losses / len(pnl_list)) if pnl_list else 0.0
        total_pnl = float(sum(pnl_list))
        ret_pct = (equity["equity"].iloc[-1] / self.initial_equity - 1.0) if len(equity) else 0.0
        mdd = self._max_drawdown(equity["equity"]) if len(equity) else 0.0

        return {
            "initial_equity": self.initial_equity,
            "final_equity": float(equity["equity"].iloc[-1]) if len(equity) else self.initial_equity,
            "return_pct": float(ret_pct),
            "max_drawdown_pct": float(mdd),
            "num_trades": n_trades,
            "win_rate": float(win_rate),
            "loss_rate": float(loss_rate),
            "total_realized_pnl": total_pnl,
        }



# ---------- Example usage (optional) ----------

if __name__ == "__main__":
    # Example: run on an existing OHLCV DataFrame `df`
    # The DataFrame must have columns: open, high, low, close (and ideally volume)
    # If indicators aren't present, they'll be added to match the live bot exactly.
    #
    # For a quick demo you could load your saved bars CSV:
    # df = pd.read_csv("bars.csv", parse_dates=["timestamp"]).set_index("timestamp")
    #
    # Or, if you want to fetch via your live bot (requires API keys/environment ready):
    # from alpaca_crypto_bot import TradingBotConfig, TradingBot
    # cfg = TradingBotConfig(symbol="XRP/USD")
    # bot = TradingBot(config=cfg)
    # df = bot.get_historical_bars(cfg.symbol, cfg.history_timeframe, days_back=365)

    raise SystemExit("Import Backtester and run it with your OHLCV DataFrame in your pipeline.")
