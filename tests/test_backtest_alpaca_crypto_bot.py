"""Unit tests for :class:`~alpaca_crypto_bot.backtest_alpaca_crypto_bot.Backtester`.

This module validates offline backtesting: configuration rules, input data
requirements, indicator preparation (auto or precomputed), warmup behavior,
entry/exit logic with trailing stops, position sizing modes, and summary metrics.

No Alpaca API calls or network I/O are required; tests use synthetic OHLCV series
from :func:`build_ohlcv_series`.

Test layout
-----------
- :class:`TestBacktestConfig` — ``BacktestConfig.validate()`` sizing and range rules.
- :class:`TestBacktesterInit` — DataFrame schema, index type, indicator columns.
- :class:`TestBacktesterLogic` — ``run()`` outcomes: warmup, trades, equity, RSI toggle.

Example usage
-------------
Run the full module::

    pytest tests/test_backtest_alpaca_crypto_bot.py -v

Run a single test class::

    pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic -v

Run one test method::

    pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic::test_entry_and_stopout_with_trailing_stop -v

Filter by keyword::

    pytest tests/test_backtest_alpaca_crypto_bot.py -k "risk_percentage" -v

Run via unittest::

    python -m unittest tests.test_backtest_alpaca_crypto_bot -v
"""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, UTC

import numpy as np
import pandas as pd

from alpaca_crypto_bot import Backtester, BacktestConfig, TradingBot


def build_ohlcv_series(
    n: int = 300,
    start: datetime | None = None,
    base: float = 2.00,
    step: float = 0.002,
    spread: float = 0.01,
    add_drop_at: int | None = None,
    drop_to: float = 1.40,
) -> pd.DataFrame:
    """Build a synthetic UTC OHLCV series for backtest scenarios.

    Produces a steady uptrend with tight candles (small ATR). Optionally replaces
    the tail from ``add_drop_at`` onward with a linear drop to ``drop_to`` to
    trigger a trailing stop-out after an entry.

    Args:
        n: Number of one-minute bars.
        start: First bar timestamp (UTC-aware). Defaults to ``now - n minutes``.
        base: Starting close price before the slope is applied.
        step: Per-bar increment added to ``close`` during the uptrend.
        spread: Total high-low range around ``close`` (split evenly for open/high/low).
        add_drop_at: Bar index where the drop segment begins; ``None`` skips the drop.
        drop_to: Target close at the final bar when a drop segment is used.

    Returns:
        DataFrame with UTC ``DatetimeIndex`` and columns ``open``, ``high``, ``low``,
        ``close``, ``volume``, ``trade_count``, ``vwap``, ``symbol``.

    Example:
        Uptrend only (warmup / no stop-out)::

            df = build_ohlcv_series(n=100)

        Uptrend then sharp drop (entry + stop-out tests)::

            df = build_ohlcv_series(n=362, add_drop_at=260, drop_to=1.50)

        Feed into a backtester::

            cfg = BacktestConfig(fixed_trade_size_usd=100.0)
            result = Backtester(df, initial_equity=1000.0, config=cfg).run()
    """
    start = start or (datetime.now(UTC) - timedelta(minutes=n))
    idx = pd.date_range(start=start, periods=n, freq="min", tz=UTC)

    close = base + np.arange(n) * step
    if add_drop_at is not None and 0 <= add_drop_at < n:
        close[add_drop_at:] = np.linspace(close[add_drop_at], drop_to, n - add_drop_at)

    df = pd.DataFrame(index=idx)
    df["close"] = close
    half = spread / 2.0
    df["open"] = df["close"] - half
    df["high"] = df["close"] + half
    df["low"] = df["close"] - half
    df["volume"] = 50
    df["trade_count"] = 3
    df["vwap"] = df["close"]
    df["symbol"] = "XRP/USD"
    return df


class TestBacktestConfig(unittest.TestCase):
    """Tests for :meth:`~alpaca_crypto_bot.backtest_alpaca_crypto_bot.BacktestConfig.validate`.

    Ensures exactly one of ``risk_percentage`` or ``fixed_trade_size_usd`` is set
    and that numeric fields stay within allowed ranges.
    """

    def test_validation_requires_exactly_one_sizing(self):
        """Reject invalid sizing combinations and accept one valid mode.

        Covers: neither sizing, both sizing, out-of-range risk/fixed size, and
        valid ``risk_percentage`` or ``fixed_trade_size_usd`` configs.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktestConfig::test_validation_requires_exactly_one_sizing -v
        """
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=None, fixed_trade_size_usd=None).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=0.5, fixed_trade_size_usd=100).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=0.0).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=1.5).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(fixed_trade_size_usd=0).validate()
        BacktestConfig(risk_percentage=0.5).validate()
        BacktestConfig(fixed_trade_size_usd=100).validate()


class TestBacktesterInit(unittest.TestCase):
    """Tests for :class:`~alpaca_crypto_bot.backtest_alpaca_crypto_bot.Backtester` construction.

    Verifies input DataFrame requirements and whether indicators are computed
    automatically or taken from pre-enriched history.
    """

    def test_requires_datetime_index_and_ohlc(self):
        """Raise ``ValueError`` when the index is not datetime-like or OHLC is incomplete.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterInit::test_requires_datetime_index_and_ohlc -v
        """
        df = pd.DataFrame(
            {"open": [1], "high": [1], "low": [1], "close": [1]},
            index=[0],
        )
        with self.assertRaises(ValueError):
            Backtester(df, initial_equity=1000, config=BacktestConfig(fixed_trade_size_usd=100))

        df2 = build_ohlcv_series(n=5)
        df2 = df2.drop(columns=["open"])
        with self.assertRaises(ValueError):
            Backtester(df2, initial_equity=1000, config=BacktestConfig(fixed_trade_size_usd=100))

    def test_auto_adds_indicators_if_missing(self):
        """Compute SMA, ATR, and RSI via :meth:`TradingBot.add_indicators` when absent.

        Requires enough bars (``n >= 260``) for the default SMA 200 window.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterInit::test_auto_adds_indicators_if_missing -v
        """
        df = build_ohlcv_series(n=260)
        bt = Backtester(df, initial_equity=1000.0, config=BacktestConfig(fixed_trade_size_usd=100))
        for col in ["DC_Upper", "ATR", "RSI", "ADX_14", "Vol_SMA_20"]:
            self.assertIn(col, bt.data.columns)

    def test_uses_existing_indicators_when_provided(self):
        """Skip auto-indicator computation when SMA/ATR/RSI columns already exist.

        Precomputes indicators with the same helper as the live bot to assert parity.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterInit::test_uses_existing_indicators_when_provided -v
        """
        df = build_ohlcv_series(n=260)
        df_ind = TradingBot.add_indicators(
            df, donchian_length=20, atr_period=14, rsi_period=14
        )
        bt = Backtester(df_ind, initial_equity=1000.0, config=BacktestConfig(fixed_trade_size_usd=100))
        for col in ["DC_Upper", "ATR", "RSI", "ADX_14", "Vol_SMA_20"]:
            self.assertIn(col, bt.data.columns)


class TestBacktesterLogic(unittest.TestCase):
    """Integration tests for :meth:`~alpaca_crypto_bot.backtest_alpaca_crypto_bot.Backtester.run`.

    Exercises end-to-end simulation: warmup gating, buy/sell cycles, equity curve
    length, summary metrics, risk-based sizing, and the ``require_rsi`` flag.
    """

    def test_warmup_no_trades_when_history_shorter_than_donchian_length(self):
        """Produce no trades when history is shorter than the donchian_length.

        Warmup blocks entries; equity stays at ``initial_equity``.
        """
        df = build_ohlcv_series(n=15, step=0.01, spread=0.01)
        cfg = BacktestConfig(fixed_trade_size_usd=100, donchian_length=20, require_adx=False, require_volume=False)
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()
        self.assertTrue(res.trades.empty)
        self.assertEqual(len(res.equity_curve), len(df))
        self.assertAlmostEqual(res.summary["initial_equity"], res.summary["final_equity"], places=8)
        self.assertEqual(res.summary["num_trades"], 0)

    def test_entry_and_stopout_with_trailing_stop(self):
        """Complete one round-trip: BUY on uptrend, SELL when price drops through stop.

        Uses a late sharp drop (``add_drop_at=260``) and ``fixed_trade_size_usd`` for
        deterministic sizing. Asserts trade counts, equity curve length, PnL consistency,
        and summary fields ``max_drawdown_pct`` / ``return_pct``.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic::test_entry_and_stopout_with_trailing_stop -v
        """
        df = build_ohlcv_series(n=362, add_drop_at=260, drop_to=1.50, step=0.01, spread=0.01)
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,
            stop_multiplier=5.0,
            donchian_length=20,
            atr_period=14,
            rsi_period=14,
            require_adx=False,
            require_volume=False,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        buys = res.trades[res.trades["action"] == "BUY"]
        sells = res.trades[res.trades["action"].str.startswith("SELL")]
        self.assertGreaterEqual(len(buys), 1)
        self.assertGreaterEqual(len(sells), 1)
        self.assertEqual(res.summary["num_trades"], len(sells))

        self.assertEqual(len(res.equity_curve), len(df))
        total_pnl = float(res.summary["total_realized_pnl"])
        expected_final = 1000.0 + total_pnl
        self.assertAlmostEqual(res.summary["final_equity"], expected_final, places=6)

        self.assertIn("max_drawdown_pct", res.summary)
        self.assertAlmostEqual(
            res.summary["return_pct"],
            res.summary["final_equity"] / res.summary["initial_equity"] - 1.0,
            places=10,
        )

    def test_risk_percentage_sizing_reserves_and_restores_equity(self):
        """Reserve notional on BUY and restore ``available_equity`` after SELL.

        With ``risk_percentage=0.25``, the first BUY should leave roughly
        ``initial_equity * 0.75`` available; the last SELL should align
        ``available_equity`` with ``realized_equity``.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic::test_risk_percentage_sizing_reserves_and_restores_equity -v
        """
        df = build_ohlcv_series(n=300, add_drop_at=260, drop_to=1.50, step=0.01, spread=0.01)
        cfg = BacktestConfig(
            risk_percentage=0.25,
            stop_multiplier=5.0,
            require_adx=False,
            require_volume=False,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        first_buy = res.trades[res.trades["action"] == "BUY"].iloc[0]
        self.assertAlmostEqual(float(first_buy["available_equity"]), 1000.0 - 1000.0 * 0.25, places=6)

        last_sell = res.trades[res.trades["action"] == "SELL"].iloc[-1]
        self.assertAlmostEqual(
            float(last_sell["available_equity"]),
            float(last_sell["realized_equity"]),
            places=10,
        )

    def test_require_rsi_toggle(self):
        """Allow entries without RSI > 50 when ``require_rsi=False``.

        SMA ordering can still trigger a BUY on a moderate uptrend even if RSI would
        otherwise block entry.

        Example:
            Run only this test::

                pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic::test_require_rsi_toggle -v
        """
        df = build_ohlcv_series(n=260, step=0.01, spread=0.01)
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,
            stop_multiplier=5.0,
            require_rsi=False,
            require_adx=False,
            require_volume=False,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        self.assertTrue((res.trades["action"] == "BUY").any())
        self.assertEqual(len(res.equity_curve), len(df))

    def test_volume_surge_filter(self):
        """Verify that require_volume=True blocks entry when volume is flat, and allows entry when volume surges."""
        # Scenario A: Flat volume
        df_flat = build_ohlcv_series(n=260, step=0.01, spread=0.01)
        cfg_flat = BacktestConfig(
            fixed_trade_size_usd=100.0,
            stop_multiplier=5.0,
            require_rsi=False,
            require_adx=False,
            require_volume=True,
            vol_surge_factor=1.5,
        )
        # Flat volume (50 constantly) -> no entry should occur
        bt_flat = Backtester(df_flat, initial_equity=1000.0, config=cfg_flat)
        res_flat = bt_flat.run()
        self.assertTrue(res_flat.trades.empty)

        # Scenario B: Surging volume
        df_surge = build_ohlcv_series(n=260, step=0.01, spread=0.01)
        # Induce a volume surge at the last few bars
        df_surge.loc[df_surge.index[-5:], "volume"] = 500.0
        bt_surge = Backtester(df_surge, initial_equity=1000.0, config=cfg_flat)
        res_surge = bt_surge.run()
        # Should now enter BUY
        self.assertTrue((res_surge.trades["action"] == "BUY").any())

    def test_adx_filter(self):
        """Verify require_adx=True blocks entry when ADX <= 25, and allows entry when ADX > 25."""
        df = build_ohlcv_series(n=260, step=0.01, spread=0.01)
        # Precompute indicators with short windows to satisfy alignment
        df_ind = TradingBot.add_indicators(
            df, donchian_length=20, atr_period=14, rsi_period=14
        )
        
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,
            stop_multiplier=5.0,
            require_rsi=False,
            require_adx=True,
            adx_threshold=25.0,
            require_volume=False,
        )

        # Low ADX -> block
        df_low = df_ind.copy()
        df_low["ADX_14"] = 10.0
        bt_low = Backtester(df_low, initial_equity=1000.0, config=cfg)
        res_low = bt_low.run()
        self.assertTrue(res_low.trades.empty)

        # High ADX -> entry
        df_high = df_ind.copy()
        df_high["ADX_14"] = 30.0
        bt_high = Backtester(df_high, initial_equity=1000.0, config=cfg)
        res_high = bt_high.run()
        self.assertTrue((res_high.trades["action"] == "BUY").any())

    def test_cooldown_filter(self):
        """Verify cooldown_bars prevents immediate re-entry after a stop-out."""
        idx = pd.date_range(start="2026-01-01", periods=100, freq="min", tz=UTC)
        df = pd.DataFrame(index=idx)
        # Setup prices: entry at 10.0, stop at 10 - 5 * 0.1 = 9.5
        # Drop price at bar 5 to 9.0 to trigger stop-out
        close = np.full(100, 10.0)
        close[5] = 9.0
        
        df["close"] = close
        df["open"] = close
        df["high"] = close
        df["low"] = close
        df["volume"] = 100.0
        df["symbol"] = "XRP/USD"
        
        # Add required indicator columns to bypass calculation and keep them constant/bullish
        # DC_Upper set below close so breakout fires: close[i] > DC_Upper[i-1]
        df["DC_Upper"] = 9.5
        df["ATR"] = 0.1
        df["RSI"] = 60.0
        df["ADX_14"] = 30.0
        df["Vol_SMA_20"] = 50.0
        df["ATR_Percentile"] = 50.0
        
        
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,
            stop_multiplier=5.0,
            donchian_length=20,
            require_rsi=True,
            require_adx=True,
            require_volume=True,
            cooldown_bars=20,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()
        
        buys = res.trades[res.trades["action"] == "BUY"]
        sells = res.trades[res.trades["action"] == "SELL"]
        
        # Should buy at bar 1
        self.assertEqual(buys.iloc[0]["timestamp"], df.index[1])
        # Should sell (stop-out) at bar 5
        self.assertEqual(sells.iloc[0]["timestamp"], df.index[5])
        
        # Second buy should occur after cooldown (bar 5 + 20 + 1 = 26)
        self.assertEqual(buys.iloc[1]["timestamp"], df.index[26])

    def test_adaptive_atr_stop(self):
        """Verify dynamic ATR multipliers (2.5x, 3.5x, 5.0x) based on ATR_Percentile."""
        idx = pd.date_range(start="2026-01-01", periods=10, freq="min", tz=UTC)
        df = pd.DataFrame(index=idx)
        close = np.full(10, 10.0)
        df["close"] = close
        df["open"] = close
        df["high"] = close
        df["low"] = close
        df["volume"] = 100.0
        df["symbol"] = "XRP/USD"
        
        # Bullish indicator stack to trigger entry (DC_Upper below close for breakout)
        df["DC_Upper"] = 9.5
        df["ATR"] = 1.0
        df["RSI"] = 60.0
        df["ADX_14"] = 30.0
        df["Vol_SMA_20"] = 50.0
        
        # Test low volatility (ATR_Percentile = 15.0 -> multiplier = 2.5)
        df_low = df.copy()
        df_low["ATR_Percentile"] = 15.0
        cfg_low = BacktestConfig(fixed_trade_size_usd=100.0, require_rsi=True, require_adx=False, require_volume=False)
        bt_low = Backtester(df_low, initial_equity=1000.0, config=cfg_low)
        res_low = bt_low.run()
        buy_low = res_low.trades[res_low.trades["action"] == "BUY"].iloc[0]
        # stop = 10.0 - 2.5 * 1.0 = 7.5
        self.assertAlmostEqual(buy_low["stop"], 7.5)

        # Test normal volatility (ATR_Percentile = 50.0 -> multiplier = 3.5)
        df_normal = df.copy()
        df_normal["ATR_Percentile"] = 50.0
        bt_normal = Backtester(df_normal, initial_equity=1000.0, config=cfg_low)
        res_normal = bt_normal.run()
        buy_normal = res_normal.trades[res_normal.trades["action"] == "BUY"].iloc[0]
        # stop = 10.0 - 3.5 * 1.0 = 6.5
        self.assertAlmostEqual(buy_normal["stop"], 6.5)

        # Test high volatility (ATR_Percentile = 85.0 -> multiplier = 5.0)
        df_high = df.copy()
        df_high["ATR_Percentile"] = 85.0
        bt_high = Backtester(df_high, initial_equity=1000.0, config=cfg_low)
        res_high = bt_high.run()
        buy_high = res_high.trades[res_high.trades["action"] == "BUY"].iloc[0]
        # stop = 10.0 - 5.0 * 1.0 = 5.0
        self.assertAlmostEqual(buy_high["stop"], 5.0)

    def test_partial_take_profit_scaling(self):
        """Verify TP1 at 1R (sell 33%, stop to breakeven) and TP2 at 2R (sell another 33%, resume trail)."""
        idx = pd.date_range(start="2026-01-01", periods=10, freq="min", tz=UTC)
        df = pd.DataFrame(index=idx)
        # Entry price: 10.0. ATR = 0.2. stop_mult = 5.0. Stop = 10 - 5*0.2 = 9.0.
        # R = 1.0. Prepended 9.0 price to shift breakout entry to bar 1 (where close = 10.0).
        close = [9.0, 10.0, 11.1, 12.1, 9.9, 9.9, 9.9, 9.9, 9.9, 9.9]
        df["close"] = close
        df["open"] = close
        df["high"] = close
        df["low"] = close
        df["volume"] = 100.0
        df["symbol"] = "XRP/USD"
        
        df["DC_Upper"] = 9.5
        df["ATR"] = 0.2
        df["RSI"] = 60.0
        df["ADX_14"] = 30.0
        df["Vol_SMA_20"] = 50.0
        df["ATR_Percentile"] = 80.0
        
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,
            require_rsi=True,
            require_adx=False,
            require_volume=False,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()
        
        # Verify trades
        trades = res.trades
        buys = trades[trades["action"] == "BUY"]
        tp1s = trades[trades["action"] == "SELL_TP1"]
        tp2s = trades[trades["action"] == "SELL_TP2"]
        sells = trades[trades["action"] == "SELL"]
        
        self.assertEqual(len(buys), 1)
        self.assertEqual(len(tp1s), 1)
        self.assertEqual(len(tp2s), 1)
        self.assertEqual(len(sells), 1)
        
        # Check quantities
        initial_qty = buys.iloc[0]["quantity"]
        self.assertAlmostEqual(initial_qty, 10.0)
        self.assertAlmostEqual(tp1s.iloc[0]["quantity"], 3.3)
        self.assertAlmostEqual(tp2s.iloc[0]["quantity"], 3.3)
        self.assertAlmostEqual(sells.iloc[0]["quantity"], 3.4)
        
        # Check stops
        self.assertAlmostEqual(tp1s.iloc[0]["stop"], 10.0)
        self.assertAlmostEqual(tp2s.iloc[0]["stop"], 11.1)

    def test_max_drawdown_circuit_breaker(self):
        """Verify max peak-to-trough drawdown circuit breaker closes positions and halts trading."""
        idx = pd.date_range(start="2026-01-01", periods=10, freq="min", tz=UTC)
        df = pd.DataFrame(index=idx)
        close = [10.0, 10.0, 8.5, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        df["close"] = close
        df["open"] = close
        df["high"] = close
        df["low"] = close
        df["volume"] = 100.0
        df["symbol"] = "XRP/USD"
        
        df["DC_Upper"] = 9.5
        df["ATR"] = 0.5
        df["RSI"] = 60.0
        df["ADX_14"] = 30.0
        df["Vol_SMA_20"] = 50.0
        df["ATR_Percentile"] = 80.0
        
        cfg = BacktestConfig(
            fixed_trade_size_usd=500.0,
            stop_multiplier=100.0,
            require_rsi=True,
            require_adx=False,
            require_volume=False,
            max_drawdown_limit=0.10,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()
        
        trades = res.trades
        sell_cbs = trades[trades["action"] == "SELL_CB"]
        self.assertEqual(len(sell_cbs), 1)
        self.assertEqual(len(trades[trades["action"] == "BUY"]), 1)

    def test_clear_analytics(self):
        """Verify that Backtester clears existing analytics directories if clear_analytics is True, and keeps them if False."""
        import tempfile
        import shutil
        import os

        # Setup input data
        idx = pd.date_range(start="2026-01-01", periods=10, freq="min", tz=UTC)
        df = pd.DataFrame(index=idx)
        df["close"] = 10.0
        df["open"] = 10.0
        df["high"] = 10.0
        df["low"] = 10.0
        df["volume"] = 100.0
        df["symbol"] = "XRP/USD"
        df["DC_Upper"] = 9.5
        df["ATR"] = 1.0
        df["RSI"] = 60.0
        df["ADX_14"] = 30.0
        df["Vol_SMA_20"] = 50.0
        df["ATR_Percentile"] = 50.0

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Test clear_analytics=True
            trades_dir = os.path.join(tmpdir, "bt_trades", "symbol=XRP_USD")
            equity_dir = os.path.join(tmpdir, "bt_equity", "symbol=XRP_USD")
            os.makedirs(trades_dir, exist_ok=True)
            os.makedirs(equity_dir, exist_ok=True)

            # Create dummy files
            dummy_trade_file = os.path.join(trades_dir, "dummy.parquet")
            dummy_equity_file = os.path.join(equity_dir, "dummy.parquet")
            with open(dummy_trade_file, "w") as f:
                f.write("data")
            with open(dummy_equity_file, "w") as f:
                f.write("data")

            self.assertTrue(os.path.exists(dummy_trade_file))
            self.assertTrue(os.path.exists(dummy_equity_file))

            cfg = BacktestConfig(
                fixed_trade_size_usd=100.0,
                analytics_uri=tmpdir,
                clear_analytics=True,
                require_adx=False,
                require_volume=False,
            )

            # Instantiating Backtester should trigger the clearing logic
            bt = Backtester(df, initial_equity=1000.0, config=cfg)
            bt.sink.close() # Clean up the sink

            # Directories should be cleared
            self.assertFalse(os.path.exists(trades_dir))
            self.assertFalse(os.path.exists(equity_dir))

        with tempfile.TemporaryDirectory() as tmpdir:
            # 2. Test clear_analytics=False
            trades_dir = os.path.join(tmpdir, "bt_trades", "symbol=XRP_USD")
            equity_dir = os.path.join(tmpdir, "bt_equity", "symbol=XRP_USD")
            os.makedirs(trades_dir, exist_ok=True)
            os.makedirs(equity_dir, exist_ok=True)

            dummy_trade_file = os.path.join(trades_dir, "dummy.parquet")
            dummy_equity_file = os.path.join(equity_dir, "dummy.parquet")
            with open(dummy_trade_file, "w") as f:
                f.write("data")
            with open(dummy_equity_file, "w") as f:
                f.write("data")

            cfg = BacktestConfig(
                fixed_trade_size_usd=100.0,
                analytics_uri=tmpdir,
                clear_analytics=False,
                require_adx=False,
                require_volume=False,
            )

            bt = Backtester(df, initial_equity=1000.0, config=cfg)
            bt.sink.close() # Clean up the sink

            # Directories should still exist
            self.assertTrue(os.path.exists(dummy_trade_file))
            self.assertTrue(os.path.exists(dummy_equity_file))


if __name__ == "__main__":
    unittest.main()
