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
        if self.cfg.risk_percentage is not None:
            return self.realized_equity * self.cfg.risk_percentage
        # else fixed
        return self.cfg.fixed_trade_size_usd  # type: ignore[return-value]

    # ----- Entry/Exit conditions -----

    def _entry_signal(self, i: int) -> bool:
        row = self.data.iloc[i]
        # Avoid NaNs during warmup
        if any(pd.isna(row[f"SMA_{p}"]) for p in self.cfg.sma_periods) or pd.isna(row["RSI"]) or pd.isna(row["ATR"]):
            return False
        s, m, l = (row[f"SMA_{p}"] for p in self.cfg.sma_periods)
        rsi_ok = (row["RSI"] > 50) if self.cfg.require_rsi else True
        return (s > m > l) and rsi_ok

    def _update_trailing_stop(self, price: float, atr: float) -> None:
        assert self.position is not None
        new_stop = price - (self.cfg.stop_multiplier * atr)
        if new_stop > self.position.stop:
            self.position.stop = new_stop

    # ----- Logging helpers -----

    def _log_trade(self, action: str, ts: pd.Timestamp, price: float, qty: float, stop: Optional[float]) -> None:
        rec = {
            "action": action,
            "timestamp": pd.to_datetime(ts),
            "price": float(price),
            "quantity": float(qty),
            "stop": (float(stop) if stop is not None else np.nan),
            "realized_equity": float(self.realized_equity),
            "available_equity": float(self.available_equity),
        }
        LOG.info("bt_trade_event", extra={k: (float(v) if isinstance(v, (int, float)) else v)
                                        for k, v in rec.items() if k != "timestamp"})
        try:
            self.sink.write("bt_trades", {k: v for k, v in rec.items() if k != "timestamp"},
                            pd.to_datetime(ts).to_pydatetime())
        except Exception as e:
            LOG.error("parquet_write_error", extra={"dataset": "bt_trades", "message": str(e)})
        self._trades.append(rec)

    def _log_equity_point(self, ts: pd.Timestamp) -> None:
        self._equity_curve.append((pd.to_datetime(ts), float(self.realized_equity)))
        LOG.info("bt_equity_snapshot", extra={"equity": float(self.realized_equity)})
        try:
            self.sink.write("bt_equity", {"equity": float(self.realized_equity)},
                            pd.to_datetime(ts).to_pydatetime())
        except Exception as e:
            LOG.error("parquet_write_error", extra={"dataset": "bt_equity", "message": str(e)})

    # ----- Backtest step -----

    def _step(self, i: int) -> None:
        ts = self.data.index[i]
        price = float(self.data["close"].iloc[i])
        atr = float(self.data["ATR"].iloc[i])
        rsi = float(self.data["RSI"].iloc[i]) if not pd.isna(self.data["RSI"].iloc[i]) else np.nan

        # 1) No position: check entry
        if self.position is None:
            if self._entry_signal(i):
                notional = self._notional_for_entry(price)
                if notional <= 0:
                    self._log_equity_point(ts)
                    return
                qty = notional / price
                stop = price - (self.cfg.stop_multiplier * atr)
                self.position = Position(entry_price=price, stop=stop, quantity=qty, entry_timestamp=ts)
                # Reserve notional from "available_equity" (matches prior script's ADJUST_EQUITY)
                self.available_equity = self.realized_equity - notional
                self._log_trade("BUY", ts, price, qty, stop)
                self._log_equity_point(ts)
                return

            # no entry
            self._log_equity_point(ts)
            return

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
        """
        Execute the backtest over the full dataset.
        Returns:
            BacktestResult with trades, equity curve, and summary metrics.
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
