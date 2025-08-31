# backtest_alpaca_crypto_bot.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Reuse indicator calculations from the live bot
# Expecting package layout:
# src/
#   alpaca_crypto_bot/
#       __init__.py -> exports TradingBot, TradingBotConfig
#       trading_bot.py
from alpaca_crypto_bot import TradingBot
from alpaca_crypto_bot.parquet_sink import ParquetSink
from alpaca_crypto_bot.logging_setup import LOG


# ---------- Configs & Results ----------

@dataclass
class BacktestConfig:
    """
    Configuration for the SMA/ATR/RSI backtest.

    Attributes:
        sma_periods: Periods for moving averages [short, medium, long].
        atr_period: Period for ATR.
        rsi_period: Period for RSI.
        stop_multiplier: ATR multiple for the trailing stop.
        risk_percentage: If provided, position notional = equity * risk_percentage.
        fixed_trade_size_usd: If provided (and risk_percentage is None), use a fixed notional.
        require_rsi: If True, apply RSI>50 filter on entries.
    """
    sma_periods: List[int] = field(default_factory=lambda: [20, 50, 200])
    atr_period: int = 14
    rsi_period: int = 14
    stop_multiplier: float = 15.0
    risk_percentage: Optional[float] = None
    fixed_trade_size_usd: Optional[float] = None
    require_rsi: bool = True
    
    # Optional analytics target (reuse live bot style); default is local folder
    analytics_uri: str = "./analytics"

    def validate(self) -> None:
        using = sum(x is not None for x in (self.risk_percentage, self.fixed_trade_size_usd))
        if using != 1:
            raise ValueError(
                "Choose exactly one sizing method: set either `risk_percentage` or `fixed_trade_size_usd`."
            )
        if self.risk_percentage is not None and not (0.0 < self.risk_percentage <= 1.0):
            raise ValueError("risk_percentage must be in (0, 1].")
        if self.fixed_trade_size_usd is not None and self.fixed_trade_size_usd <= 0:
            raise ValueError("fixed_trade_size_usd must be > 0.")    
    


@dataclass
class BacktestResult:
    """Container for backtest outputs."""
    trades: pd.DataFrame                 # rows = fills (BUY/SELL)
    equity_curve: pd.DataFrame           # columns: time, equity
    summary: Dict[str, Any]              # metrics summary


# ---------- Core Backtester ----------

@dataclass
class Position:
    entry_price: float
    stop: float
    quantity: float
    entry_timestamp: pd.Timestamp


class Backtester:
    """
    Class-based backtester that mirrors the live bot's SMA/ATR/RSI logic
    with an ATR-based trailing stop.

    It uses `TradingBot.add_indicators` so indicator math is identical to production.
    """

    def __init__(self, data: pd.DataFrame, initial_equity: float, config: BacktestConfig) -> None:
        """
        Args:
            data: Historical OHLCV DataFrame indexed by timestamp, with columns:
                  ['open','high','low','close','volume', ...]. Indicators will be added if missing.
            initial_equity: Starting equity for the backtest (realized).
            config: BacktestConfig with indicator & risk parameters.
        """
        self.cfg = config
        self.cfg.validate()

        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("`data` must be indexed by a DatetimeIndex.")

        needed_cols = {"open", "high", "low", "close"}
        if not needed_cols.issubset(set(data.columns)):
            missing = needed_cols - set(data.columns)
            raise ValueError(f"`data` missing required OHLC columns: {missing}")

        # Work on a copy to avoid modifying caller's data
        self.data = data.copy()

        # Ensure indicators exist (or compute them to match live bot)
        indicator_cols = [f"SMA_{p}" for p in self.cfg.sma_periods] + ["ATR", "RSI"]
        if not set(indicator_cols).issubset(self.data.columns):
            self.data = TradingBot.add_indicators(
                self.data,
                sma_periods=self.cfg.sma_periods,
                atr_period=self.cfg.atr_period,
                rsi_period=self.cfg.rsi_period,
            )

        # Runtime state
        self.initial_equity: float = float(initial_equity)
        self.realized_equity: float = float(initial_equity)   # BACKTEST_EQUITY (realized)
        self.available_equity: float = float(initial_equity)  # ADJUST_EQUITY (after reserving notional on BUY)
        self.position: Optional[Position] = None

        # Logs (collect first, then build DataFrames at the end to avoid concat warnings)
        self._trades: List[Dict[str, Any]] = []      # action, timestamp, price, quantity, stop, equity
        self._equity_curve: List[Tuple[pd.Timestamp, float]] = []
        
        self.sink = ParquetSink(base_uri=getattr(self.cfg, "analytics_uri", "./analytics"))
        LOG.info("bt_startup", extra={
            "sma_periods": self.cfg.sma_periods,
            "atr_period": self.cfg.atr_period,
            "rsi_period": self.cfg.rsi_period,
            "stop_multiplier": self.cfg.stop_multiplier,
            "sizing": ("risk_pct" if self.cfg.risk_percentage is not None else "fixed"),
            "initial_equity": self.initial_equity,
        })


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
            1. Indicators at bar ``i`` are non-NaN (all SMAs, ATR, RSI).
            2. SMA crossover: ``SMA_short > SMA_medium > SMA_long``.
            3. (Optional) RSI filter: ``RSI > 50`` if `require_rsi=True`.

        Args:
            i (int): Row index into ``self.data``.

        Returns:
            bool: ``True`` if the entry criteria are satisfied, else ``False``.

        Notes:
            - This reads indicator values already present in ``self.data``.
              The dataset should be precomputed (or constructed) to include
              the same indicator definitions as production.
        """
        row = self.data.iloc[i]
        # Avoid NaNs during warmup
        if any(pd.isna(row[f"SMA_{p}"]) for p in self.cfg.sma_periods) or pd.isna(row["RSI"]) or pd.isna(row["ATR"]):
            return False
        s, m, l = (row[f"SMA_{p}"] for p in self.cfg.sma_periods)
        rsi_ok = (row["RSI"] > 50) if self.cfg.require_rsi else True
        return (s > m > l) and rsi_ok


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
            "price": float(price),
            "quantity": float(qty),
            "stop": (float(stop) if stop is not None else np.nan),
            "realized_equity": float(self.realized_equity),
            "available_equity": float(self.available_equity),
        }

        # Emit structured log for quick visibility in stdout (Render/CI)
        LOG.info("bt_trade_event", extra={
            "action": rec["action"],
            "price": rec["price"],
            "quantity": rec["quantity"],
            "stop": (None if np.isnan(rec["stop"]) else float(rec["stop"])),
            "realized_equity": rec["realized_equity"],
            "available_equity": rec["available_equity"],
        })

        # Persist one row into Parquet (append-only, date-partitioned)
        try:
            self.sink.write(
                "bt_trades",
                {
                    "action": rec["action"],
                    "price": rec["price"],
                    "quantity": rec["quantity"],
                    "stop": (None if np.isnan(rec["stop"]) else float(rec["stop"])),
                    "realized_equity": rec["realized_equity"],
                    "available_equity": rec["available_equity"],
                },
                rec["timestamp"].to_pydatetime(),  # Parquet sink expects native datetime
            )
        except Exception as e:
            # Never crash a backtest on analytics persistence
            LOG.error("parquet_write_error", extra={"dataset": "bt_trades", "message": str(e)})

        # Keep the raw event for the final trades DataFrame (returned in BacktestResult)
        self._trades.append(rec)


    def _log_equity_point(self, ts: pd.Timestamp) -> None:
        """Record an equity snapshot during backtesting.

        This method captures the current realized equity at a given timestamp,
        appends it to the in-memory equity curve, and logs it for both
        monitoring (via structured logging) and offline analytics (via Parquet).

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
        # Append equity snapshot in memory for later DataFrame construction
        self._equity_curve.append((pd.to_datetime(ts), float(self.realized_equity)))

        # Structured log for monitoring
        LOG.info("bt_equity_snapshot", extra={"equity": float(self.realized_equity)})

        # Persist to Parquet analytics store (bt_equity dataset)
        try:
            self.sink.write(
                "bt_equity",
                {"equity": float(self.realized_equity)},
                pd.to_datetime(ts).to_pydatetime(),  # ensure native datetime for Parquet
            )
        except Exception as e:
            # Do not crash the backtest; log the error for investigation
            LOG.error("parquet_write_error", extra={"dataset": "bt_equity", "message": str(e)})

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

        # === 1) Entry logic ===
        # If we are flat (no open position), check if we should enter long.
        if self.position is None:
            if self._entry_signal(i):
                # Determine notional amount to allocate (risk_pct * equity OR fixed size).
                notional = self._notional_for_entry(price)
                if notional <= 0:
                    # No available equity → just log equity snapshot and skip.
                    self._log_equity_point(ts)
                    return
                # Calculate position size in units of the asset.
                qty = notional / price
                # Place initial stop based on ATR multiple.
                stop = price - (self.cfg.stop_multiplier * atr)
                # Open new position and reserve equity.
                self.position = Position(entry_price=price, stop=stop, quantity=qty, entry_timestamp=ts)
                self.available_equity = self.realized_equity - notional
                # Log the trade entry and equity snapshot.
                self._log_trade("BUY", ts, price, qty, stop)
                self._log_equity_point(ts)
                return

            # No entry signal → record equity snapshot and move on.
            self._log_equity_point(ts)
            return

        # === 2) Management logic (already in a position) ===
        # Update trailing stop to lock in profits if price has moved favorably.
        self._update_trailing_stop(price, atr)

        # Check stop-loss exit condition.
        if price <= self.position.stop:
            # Calculate realized profit/loss for the position.
            pnl = (price - self.position.entry_price) * self.position.quantity
            # Update realized and available equity.
            self.realized_equity += pnl
            self.available_equity = self.realized_equity
            # Log the exit trade (SELL) with stop information.
            self._log_trade("SELL", ts, price, self.position.quantity, self.position.stop)
            # Clear the open position.
            self.position = None
            # Record updated equity snapshot.
            self._log_equity_point(ts)
            return

        # === 3) Still holding position, no exit triggered ===
        # Record ongoing equity snapshot to track equity curve over time.
        self._log_equity_point(ts)


        # 2) Have a position: manage trail and check stopout
        self._update_trailing_stop(price, atr)

        if price <= self.position.stop:
            # Stop-out: realize PnL
            pnl = (price - self.position.entry_price) * self.position.quantity
            self.realized_equity += pnl
            self.available_equity = self.realized_equity
            self._log_trade("SELL", ts, price, self.position.quantity, self.position.stop)
            self.position = None
            self._log_equity_point(ts)
            return

        # still in trade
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

        return BacktestResult(trades=trades_df, equity_curve=eq_df, summary=summary)


    # ----- Metrics -----

    @staticmethod
    def _max_drawdown(series: pd.Series) -> float:
        """Max drawdown as a fraction (e.g., 0.25 = -25%)."""
        roll_max = series.cummax()
        dd = (series - roll_max) / roll_max.replace(0, np.nan)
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
        # Count sells as completed trades
        n_trades = int((trades["action"] == "SELL").sum()) if not trades.empty else 0

        # Compute realized PnL per completed trade
        pnl_list: List[float] = []
        if n_trades > 0:
            # Pair each SELL with the last unmatched BUY
            stack: List[Dict[str, Any]] = []
            for _, row in trades.iterrows():
                if row["action"] == "BUY":
                    stack.append(row.to_dict())
                elif row["action"] == "SELL" and stack:
                    buy = stack.pop()  # LIFO is fine for a single-position backtester
                    pnl = (row["price"] - buy["price"]) * buy["quantity"]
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
