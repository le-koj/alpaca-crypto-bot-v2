# trading_bot.py
from __future__ import annotations

import os
from contextlib import suppress
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, UTC
from typing import List, Optional

import pandas as pd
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


@dataclass
class TradingBotConfig:
    """Configuration for TradingBot."""
    
    print(f"\n-------- Setting TradeBot Configuration -------\n")
    
    symbol: str = "XRP/USD"
    symbol_alt: str = "XRPUSD"  # Some endpoints return this shape in positions
    paper: bool = True
    timezone: str = "America/New_York"

    # Indicators
    sma_periods: List[int] = field(default_factory=lambda: [20, 50, 200])
    atr_period: int = 14
    rsi_period: int = 14

    # Risk / money management
    stop_multiplier: float = 15.0  # ATR multiple
    risk_percentage: float = 0.001  # fraction of equity per trade

    # Data settings
    history_days_back: int = 365
    history_timeframe: TimeFrame = TimeFrame(amount=3, unit=TimeFrameUnit.Minute)  # matches your 3-min aggregation

    # Streaming aggregation of 1-min bars to N-minute bars
    bar_agg_minutes: int = 3  # keep as in your code (previously 15 in docstring)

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

    def __post_init__(self) -> None:
        os.makedirs(self.logs_dir, exist_ok=True)
        self.trade_log_path = os.path.join(self.logs_dir, "live_trade_log.csv")
        self.stop_change_log_path = os.path.join(self.logs_dir, "live_stoploss_change_log.csv")
        self.equity_log_path = os.path.join(self.logs_dir, "live_equity_log.csv")


class TradingBot:
    """Alpaca crypto trading bot with SMA/ATR/RSI logic and trailing stop-loss."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        config: Optional[TradingBotConfig] = None,
    ) -> None:
        """
        Args:
            api_key: Alpaca API key. If None, reads from env `ALPACA_API_KEY`.
            api_secret: Alpaca API secret. If None, reads from env `ALPACA_API_SECRET`.
            config: TradingBotConfig instance. Defaults to sensible values for paper trading.
        """
        self.cfg = config or TradingBotConfig()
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

        # Recover last state if an open position exists and logs present
        self._maybe_load_logs()

    # ---------- Setup & Utilities ----------

    def _maybe_load_logs(self) -> None:
        """Load logs from disk if there are open positions (resume trailing stop)."""
        try:
            positions = self.get_all_positions()
            if positions:
                if os.path.exists(self.cfg.trade_log_path):
                    self.trade_log_df = pd.read_csv(self.cfg.trade_log_path)
                if os.path.exists(self.cfg.stop_change_log_path):
                    self.stop_change_log_df = pd.read_csv(self.cfg.stop_change_log_path)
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
        """
        Append a single row to `df` without triggering Pandas' concat-on-empty warning.
        Ensures NA types are compatible with column dtypes.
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
        """Return all open positions."""
        return self.trade_client.get_all_positions()

    def close_all_positions(self):
        """Close all positions and cancel open orders."""
        return self.trade_client.close_all_positions(cancel_orders=True)

    def get_all_open_orders(self):
        """Return all open orders."""
        params = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        return self.trade_client.get_orders(params)

    def get_account_equity(self) -> float:
        """Return current account equity."""
        account = self.trade_client.get_account()
        return float(account.equity)

    # ---------- Market Data ----------

    def get_current_price(self, symbol: str, side: str = "ASK") -> float:
        """
        Get current quote price.

        Args:
            symbol: e.g., "XRP/USD".
            side: "ASK" or "BID".

        Returns:
            Latest ask/bid price.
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
        """
        Fetch historical bars.

        Args:
            symbol: Symbol like "XRP/USD".
            timeframe: Alpaca TimeFrame.
            days_back: How many days back.

        Returns:
            DataFrame indexed by timestamp.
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
        sma_periods: List[int],
        atr_period: int,
        rsi_period: int,
    ) -> pd.DataFrame:
        """
        Add SMA, ATR, RSI columns to OHLCV data.
        """
        d = df.copy()
        # SMAs
        for p in sma_periods:
            d[f"SMA_{p}"] = d["close"].rolling(window=p).mean()

        # ATR
        high_low = d["high"] - d["low"]
        high_prevclose = (d["high"] - d["close"].shift(1)).abs()
        low_prevclose = (d["low"] - d["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_prevclose, low_prevclose], axis=1).max(axis=1)
        d["ATR"] = true_range.rolling(window=atr_period).mean()

        # RSI
        delta = d["close"].diff()
        gain = delta.clip(lower=0).rolling(window=rsi_period).mean()
        loss = (-delta.clip(upper=0)).rolling(window=rsi_period).mean()
        rs = gain / loss
        d["RSI"] = 100 - (100 / (1 + rs))
        return d

    # ---------- Logging ----------

    def log_trade(self, action: str, symbol: str, price: float, quantity: float, stop_loss: Optional[float] = None) -> None:
        """Append a trade event to trade_log_df and persist."""
        new_row = {
            "timestamp": datetime.now(UTC),
            "action": action,
            "symbol": symbol,
            "price": price,
            "quantity": quantity,
            "stop_loss": stop_loss,
        }
        #self.trade_log_df = pd.concat([self.trade_log_df, pd.DataFrame([new_row])], ignore_index=True)
        #self.trade_log_df.loc[len(self.trade_log_df)] = new_row
        self._append_row(self.trade_log_df, new_row)
        self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
        print(f"[log] {action} {quantity} {symbol} @ {price} SL={stop_loss}")

    def log_equity(self, equity_change: float, total_equity: float) -> None:
        """Append an equity change event and persist."""
        new_row = {"timestamp": datetime.now(UTC), "equity_change": equity_change, "total_equity": total_equity}
        #self.equity_log_df = pd.concat([self.equity_log_df, pd.DataFrame([new_row])], ignore_index=True)
        #self.equity_log_df.loc[len(self.equity_log_df)] = new_row
        self._append_row(self.equity_log_df, new_row)
        self.equity_log_df.to_csv(self.cfg.equity_log_path, index=False)
        print(f"[equity] Δ={equity_change}, total={total_equity}")

    def log_stoploss_change(self, stop_loss: float, symbol: str, quantity: float, cost: float, new_price: float) -> None:
        """Append a stop-loss change and persist."""
        new_row = {
            "timestamp": datetime.now(UTC),
            "stop_loss": stop_loss,
            "symbol": symbol,
            "quantity": quantity,
            "cost": cost,
            "new_price": new_price,
        }
        #self.stop_change_log_df = pd.concat([self.stop_change_log_df, pd.DataFrame([new_row])], ignore_index=True)
        #self.stop_change_log_df.loc[len(self.stop_change_log_df)] = new_row
        self._append_row(self.stop_change_log_df, new_row)
        self.stop_change_log_df.to_csv(self.cfg.stop_change_log_path, index=False)
        print(f"[stop] SL -> {stop_loss}")

    # ---------- Trading ----------

    def submit_limit(self, side: OrderSide, symbol: str, qty: float, limit_price: float):
        """Submit a limit order."""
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
        """
        Execute orders as LIMIT (mirrors your original).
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
        """
        SMA/ATR/RSI entry + trailing stop exit.
        """
        latest = data.iloc[-1]
        price_ask = self.get_current_price(self.cfg.symbol, side="ASK")
        price_bid = self.get_current_price(self.cfg.symbol, side="BID")
        atr = latest["ATR"]
        rsi = latest["RSI"]
        sma_s, sma_m, sma_l = (latest[f"SMA_{p}"] for p in self.cfg.sma_periods)

        positions = self.get_all_positions()
        open_orders = self.get_all_open_orders()

        # No position, no orders -> evaluate entry
        if not positions and not open_orders:
            print("[logic] evaluating entry ...")
            if (sma_s > sma_m > sma_l) and (rsi > 50):
                equity = self.get_account_equity()
                trade_size_usd = equity * self.cfg.risk_percentage
                qty = trade_size_usd / price_ask if price_ask > 0 else 0.0
                if qty <= 0:
                    print("[logic] qty<=0; skip")
                    return
                stop_loss = price_ask - (self.cfg.stop_multiplier * atr)
                order = self.live_trade("BUY", self.cfg.symbol, qty, price_ask)
                if order:
                    self.log_trade("BUY", self.cfg.symbol, price_ask, qty, stop_loss)
                    self.log_stoploss_change(stop_loss, self.cfg.symbol, qty, price_ask, price_ask)
                return
            print(f"[logic] no entry: SMA=({sma_s:.4f},{sma_m:.4f},{sma_l:.4f}) RSI={rsi:.2f}")
            return

        # Have a position (and no outstanding orders): manage trailing stop
        if positions and not open_orders:
            if self.trade_log_df.empty:
                print("[logic] no trade log to manage stop.")
                return

            last = self.trade_log_df.iloc[-1]
            current_stop = float(last["stop_loss"])
            position_qty = float(last["quantity"])
            entry_price = float(last["price"])
            new_stop = latest["close"] - (self.cfg.stop_multiplier * atr)

            # Trail up
            if new_stop > current_stop:
                self.trade_log_df.iloc[-1, self.trade_log_df.columns.get_loc("stop_loss")] = new_stop
                self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
                self.log_stoploss_change(new_stop, self.cfg.symbol, position_qty, entry_price, price_ask)

            # Stopout check (use bid to simulate exit)
            if price_bid <= current_stop:
                # find matching symbol in positions (can be "XRPUSD")
                for pos in positions:
                    if pos.symbol in (self.cfg.symbol, self.cfg.symbol_alt):
                        sell_qty = float(pos.qty)
                        order = self.live_trade("SELL", self.cfg.symbol, sell_qty, price_bid)
                        if order:
                            pnl = (price_bid - entry_price) * sell_qty
                            new_equity = self.get_account_equity() + pnl
                            self.log_trade("SELL_SL", self.cfg.symbol, price_bid, sell_qty)
                            self.log_equity(pnl, new_equity)
                return

        print("[logic] no action")

    # ---------- Streaming ----------

    async def _aggregate_bars(self, one_minute_bars: List) -> pd.DataFrame:
        """
        Aggregate N x 1-minute bars to a single bar DataFrame.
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
        """Append new bar to history and recompute indicators."""
        if self.historical_df is None:
            self.historical_df = new_bar_df
        else:
            self.historical_df = pd.concat([self.historical_df, new_bar_df])
        self.historical_df = self.add_indicators(
            self.historical_df,
            sma_periods=self.cfg.sma_periods,
            atr_period=self.cfg.atr_period,
            rsi_period=self.cfg.rsi_period,
        )
        print(self.historical_df.tail(5)) # print new historical df with indicators
        return self.historical_df

    async def _stream(self) -> None:
        """Run crypto and trade streams; aggregate 1-min bars and apply logic."""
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
        """Start the bot: prime history, then stream and trade."""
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
            sma_periods=self.cfg.sma_periods,
            atr_period=self.cfg.atr_period,
            rsi_period=self.cfg.rsi_period,
        )

        try:
            await self._stream()
        except KeyboardInterrupt:
            print("[run] Interrupted by user.")
        finally:
            # persist logs
            self.trade_log_df.to_csv(self.cfg.trade_log_path, index=False)
            self.stop_change_log_df.to_csv(self.cfg.stop_change_log_path, index=False)
            self.equity_log_df.to_csv(self.cfg.equity_log_path, index=False)
            print("[run] Logs saved. Stream stopped.")


if __name__ == "__main__":
    # Example startup
    cfg = TradingBotConfig(
        symbol="XRP/USD",
        symbol_alt="XRPUSD",
        paper=True,
        risk_percentage=0.001,
        stop_multiplier=15.0,
        bar_agg_minutes=3,
        history_timeframe=TimeFrame(amount=3, unit=TimeFrameUnit.Minute),
        history_days_back=365,
        logs_dir="./logs",
    )

    bot = TradingBot(config=cfg)
    asyncio.run(bot.run())
