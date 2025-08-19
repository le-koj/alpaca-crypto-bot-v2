# tests/test_backtest_alpaca_crypto_bot.py
import unittest
from datetime import datetime, timedelta, UTC

import numpy as np
import pandas as pd

# Package exports (per your __init__.py)
from alpaca_crypto_bot import Backtester, BacktestConfig, TradingBot


# ---------- Test helpers ----------

def build_ohlcv_series(
    n: int = 300,
    start: datetime | None = None,
    base: float = 2.00,
    step: float = 0.002,
    spread: float = 0.01,
    add_drop_at: int | None = None,
    drop_to: float = 1.40,
) -> pd.DataFrame:
    """
    Create a smooth uptrend with tight candles (small ATR) and an optional late sharp drop
    to trigger a trailing stop. Time index is timezone-aware (UTC).
    """
    start = start or (datetime.now(UTC) - timedelta(minutes=n))
    idx = pd.date_range(start=start, periods=n, freq="min", tz=UTC)

    # Build close series: steady slope, then optional drop near the end
    close = base + np.arange(n) * step
    if add_drop_at is not None and 0 <= add_drop_at < n:
        close[add_drop_at:] = np.linspace(close[add_drop_at], drop_to, n - add_drop_at)

    df = pd.DataFrame(index=idx)
    df["close"] = close
    # Tight candles keep ATR small during the climb
    half = spread / 2.0
    df["open"] = df["close"] - half
    df["high"] = df["close"] + half
    df["low"] = df["close"] - half
    # Extra fields (not used by backtester but realistic)
    df["volume"] = 50
    df["trade_count"] = 3
    df["vwap"] = df["close"]
    df["symbol"] = "XRP/USD"
    return df


class TestBacktestConfig(unittest.TestCase):
    def test_validation_requires_exactly_one_sizing(self):
        # neither sizing -> error
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=None, fixed_trade_size_usd=None).validate()
        # both sizing -> error
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=0.5, fixed_trade_size_usd=100).validate()
        # invalid ranges -> errors
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=0.0).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(risk_percentage=1.5).validate()
        with self.assertRaises(ValueError):
            BacktestConfig(fixed_trade_size_usd=0).validate()
        # valid
        BacktestConfig(risk_percentage=0.5).validate()
        BacktestConfig(fixed_trade_size_usd=100).validate()


class TestBacktesterInit(unittest.TestCase):
    def test_requires_datetime_index_and_ohlc(self):
        df = pd.DataFrame({"open": [1], "high": [1], "low": [1], "close": [1]}, index=[0])  # bad index
        with self.assertRaises(ValueError):
            Backtester(df, initial_equity=1000, config=BacktestConfig(fixed_trade_size_usd=100))

        df2 = build_ohlcv_series(n=5)
        df2 = df2.drop(columns=["open"])  # missing column
        with self.assertRaises(ValueError):
            Backtester(df2, initial_equity=1000, config=BacktestConfig(fixed_trade_size_usd=100))

    def test_auto_adds_indicators_if_missing(self):
        df = build_ohlcv_series(n=260)  # enough bars for SMA200
        # No indicators present; Backtester should compute them using TradingBot.add_indicators
        bt = Backtester(df, initial_equity=1000.0, config=BacktestConfig(fixed_trade_size_usd=100))
        # Indicators should now be present on bt.data
        for col in [f"SMA_{p}" for p in bt.cfg.sma_periods] + ["ATR", "RSI"]:
            self.assertIn(col, bt.data.columns)

    def test_uses_existing_indicators_when_provided(self):
        df = build_ohlcv_series(n=260)
        # Precompute indicators using the same function as live bot to ensure parity
        df_ind = TradingBot.add_indicators(df, sma_periods=[20, 50, 200], atr_period=14, rsi_period=14)
        bt = Backtester(df_ind, initial_equity=1000.0, config=BacktestConfig(fixed_trade_size_usd=100))
        for col in ["SMA_20", "SMA_50", "SMA_200", "ATR", "RSI"]:
            self.assertIn(col, bt.data.columns)


class TestBacktesterLogic(unittest.TestCase):
    def test_warmup_no_trades_when_all_sma_nan(self):
        # Fewer rows than the longest SMA -> warmup should block entries
        df = build_ohlcv_series(n=100)  # < 200
        cfg = BacktestConfig(fixed_trade_size_usd=100)  # default SMAs [20,50,200]
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()
        self.assertTrue(res.trades.empty)
        self.assertEqual(len(res.equity_curve), len(df))
        # Equity should remain constant (no realized PnL)
        self.assertAlmostEqual(res.summary["initial_equity"], res.summary["final_equity"], places=8)
        self.assertEqual(res.summary["num_trades"], 0)

    def test_entry_and_stopout_with_trailing_stop(self):
        """
        Build a low-ATR uptrend so entry occurs, then a sharp drop to stop out.
        Use a moderate stop multiplier to ensure the trail rises enough before the drop.
        """
        # 300 bars total, drop begins at 260 to a much lower level
        df = build_ohlcv_series(n=300, add_drop_at=260, drop_to=1.50, step=0.002, spread=0.01)
        cfg = BacktestConfig(
            fixed_trade_size_usd=100.0,  # deterministic sizing
            stop_multiplier=5.0,         # moderate trail for test stability
            sma_periods=[20, 50, 200],
            atr_period=14,
            rsi_period=14,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        # We expect exactly one complete trade (BUY then SELL on stop)
        buys = res.trades[res.trades["action"] == "BUY"]
        sells = res.trades[res.trades["action"] == "SELL"]
        self.assertGreaterEqual(len(buys), 1)
        self.assertGreaterEqual(len(sells), 1)
        self.assertEqual(res.summary["num_trades"], len(sells))  # num_trades counts completed (SELL) trades

        # Verify equity curve length and that final equity matches initial + realized pnl
        self.assertEqual(len(res.equity_curve), len(df))
        total_pnl = float(res.summary["total_realized_pnl"])
        expected_final = 1000.0 + total_pnl
        self.assertAlmostEqual(res.summary["final_equity"], expected_final, places=6)

        # Max drawdown is defined and return_pct is consistent
        self.assertIn("max_drawdown_pct", res.summary)
        self.assertAlmostEqual(
            res.summary["return_pct"],
            res.summary["final_equity"] / res.summary["initial_equity"] - 1.0,
            places=10,
        )

    def test_risk_percentage_sizing_reserves_and_restores_equity(self):
        """
        With risk_percentage sizing, available_equity should drop by the notional on BUY,
        then restore to realized_equity after SELL.
        """
        df = build_ohlcv_series(n=300, add_drop_at=260, drop_to=1.50, step=0.002, spread=0.01)
        cfg = BacktestConfig(
            risk_percentage=0.25,  # use 25% of equity for the position
            stop_multiplier=5.0,
        )
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        # On the first BUY, available_equity should be 1000 - 250 = 750 approximately
        first_buy = res.trades[res.trades["action"] == "BUY"].iloc[0]
        self.assertAlmostEqual(float(first_buy["available_equity"]), 1000.0 - 1000.0 * 0.25, places=6)

        # After SELL, available_equity should equal realized_equity (restored)
        last_sell = res.trades[res.trades["action"] == "SELL"].iloc[-1]
        self.assertAlmostEqual(
            float(last_sell["available_equity"]),
            float(last_sell["realized_equity"]),
            places=10,
        )

    def test_require_rsi_toggle(self):
        """
        When require_rsi=False, entries ignore RSI>50 but still require SMA ordering.
        We'll build a dataset where SMA condition is met early; regardless of RSI,
        an entry should be possible.
        """
        df = build_ohlcv_series(n=260, step=0.001, spread=0.01)
        cfg = BacktestConfig(fixed_trade_size_usd=100.0, stop_multiplier=5.0, require_rsi=False)
        bt = Backtester(df, initial_equity=1000.0, config=cfg)
        res = bt.run()

        self.assertTrue((res.trades["action"] == "BUY").any())
        self.assertEqual(len(res.equity_curve), len(df))


if __name__ == "__main__":
    unittest.main()
