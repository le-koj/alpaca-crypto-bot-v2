# test_alpaca_crypto_bot.py
import os
import asyncio
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from datetime import datetime, timedelta, UTC

import pandas as pd
import numpy as np

# Adjust this import if your file is named differently
from alpaca_crypto_bot import TradingBot, TradingBotConfig
TARGET = TradingBot.__module__

def make_df(n=300, start=None):
    """
    Build a simple OHLCV DataFrame with deterministic values.
    """
    start = start or (datetime.now(UTC) - timedelta(minutes=n))
    idx = pd.date_range(start=start, periods=n, freq="min")
    close = pd.Series(np.linspace(1.0, 2.0, n), index=idx)
    df = pd.DataFrame(
        {
            "open": close.values - 0.01,
            "high": close.values + 0.02,
            "low": close.values - 0.03,
            "close": close.values,
            "volume": np.random.randint(10, 100, size=n),
            "trade_count": np.random.randint(1, 10, size=n),
            "vwap": close.values,
            "symbol": ["XRP/USD"] * n,
        },
        index=idx,
    )
    return df


class AsyncTestCase(unittest.IsolatedAsyncioTestCase):
    """
    Base class to run async tests cleanly on Python 3.8+.
    """


class TestTradingBotCore(unittest.TestCase):
    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_init_and_env(self, m_trading_client, m_hist_client):
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp())
        bot = TradingBot(config=cfg)  # must pick keys from env
        self.assertIsNotNone(bot.trade_client)
        self.assertIsNotNone(bot.hist_client)
        m_trading_client.assert_called_once()
        m_hist_client.assert_called_once()

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    def test_add_indicators(self):
        df = make_df(250)
        out = TradingBot.add_indicators(
            df,
            sma_periods=[20, 50, 200],
            atr_period=14,
            rsi_period=14,
        )
        for col in ["SMA_20", "SMA_50", "SMA_200", "ATR", "RSI"]:
            self.assertIn(col, out.columns)
        self.assertTrue(np.isfinite(out["RSI"].iloc[-1]))


class TestTradingBotDataAccess(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.cfg = TradingBotConfig(logs_dir=self.tmpdir)

    def tearDown(self):
        # temp dir auto-clean handled by OS; tests don't depend on cleanup
        pass

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_get_current_price(self, m_trading_client, m_hist_client):
        bot = TradingBot(config=self.cfg)
        # mock latest quote response
        quote = {bot.cfg.symbol: SimpleNamespace(ask_price=1.23, bid_price=1.22)}
        bot.hist_client.get_crypto_latest_quote.return_value = quote

        ask = bot.get_current_price(bot.cfg.symbol, side="ASK")
        bid = bot.get_current_price(bot.cfg.symbol, side="BID")
        self.assertEqual(ask, 1.23)
        self.assertEqual(bid, 1.22)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_get_historical_bars(self, m_trading_client, m_hist_client):
        bot = TradingBot(config=self.cfg)
        # object with .df attribute as alpaca client returns
        bars_obj = SimpleNamespace(df=make_df(120))
        bot.hist_client.get_crypto_bars.return_value = bars_obj

        df = bot.get_historical_bars(bot.cfg.symbol, bot.cfg.history_timeframe, days_back=3)
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertGreater(len(df), 0)


class TestTradingBotLogging(unittest.TestCase):
    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_logging_to_csv(self, m_trading_client, m_hist_client):
        tmpdir = tempfile.mkdtemp()
        cfg = TradingBotConfig(logs_dir=tmpdir)
        bot = TradingBot(config=cfg)

        bot.log_trade("BUY", cfg.symbol, 2.5, 10.0, stop_loss=2.0)
        bot.log_equity(5.0, 1005.0)
        bot.log_stoploss_change(2.1, cfg.symbol, 10.0, 2.5, 2.6)

        self.assertTrue(os.path.exists(cfg.trade_log_path))
        self.assertTrue(os.path.exists(cfg.equity_log_path))
        self.assertTrue(os.path.exists(cfg.stop_change_log_path))

        tl = pd.read_csv(cfg.trade_log_path)
        el = pd.read_csv(cfg.equity_log_path)
        sl = pd.read_csv(cfg.stop_change_log_path)
        self.assertEqual(len(tl), 1)
        self.assertEqual(len(el), 1)
        self.assertEqual(len(sl), 1)


class TestTradingLogic(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.cfg = TradingBotConfig(logs_dir=self.tmpdir, sma_periods=[5, 10, 20], atr_period=3, rsi_period=3, stop_multiplier=5.0)

    def _prime_history_with_bullish_indicators(self, bot: TradingBot) -> pd.DataFrame:
        df = make_df(60)
        # enforce a strong uptrend on last rows so SMA5>10>20 and RSI>50
        df.loc[df.index[-10]:, "close"] = np.linspace(2.0, 3.0, 10)
        df["open"] = df["close"] - 0.01
        df["high"] = df["close"] + 0.02
        df["low"] = df["close"] - 0.03
        with_ind = TradingBot.add_indicators(df, bot.cfg.sma_periods, bot.cfg.atr_period, bot.cfg.rsi_period)
        return with_ind

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_entry_logic_places_order_and_logs(self, m_trading_client, m_hist_client):
        bot = TradingBot(config=self.cfg)
        bot.get_all_positions = mock.Mock(return_value=[])
        bot.get_all_open_orders = mock.Mock(return_value=[])
        bot.get_account_equity = mock.Mock(return_value=10000.0)
        # price
        bot.get_current_price = mock.Mock(side_effect=[2.50, 2.49])  # ask then bid

        # stub submit order
        bot.submit_limit = mock.Mock(return_value=SimpleNamespace(id="order1"))

        hist = self._prime_history_with_bullish_indicators(bot)

        # Run logic
        asyncio.run(bot.trade_logic(hist))

        # Should have placed a BUY and logged
        bot.submit_limit.assert_called_once()
        self.assertEqual(len(bot.trade_log_df), 1)
        self.assertIn("stop_loss", bot.trade_log_df.columns)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_trailing_stop_updates_and_stopout(self, m_trading_client, m_hist_client):
        bot = TradingBot(config=self.cfg)

        # Assume already in position with one trade log row
        bot.trade_log_df = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now(UTC),
                    "action": "BUY",
                    "symbol": bot.cfg.symbol,
                    "price": 2.00,
                    "quantity": 100.0,
                    "stop_loss": 1.50,
                }
            ]
        )

        # Position exists; open orders none
        pos = SimpleNamespace(symbol=bot.cfg.symbol_alt, qty="100")  # Alpaca qty is str
        bot.get_all_positions = mock.Mock(return_value=[pos])
        bot.get_all_open_orders = mock.Mock(return_value=[])

        # Prices for ask/bid during logic
        # First run: raise stop (close-ATR*mult > current)
        # Second run: stopout (bid <= current_stop)
        bot.get_current_price = mock.Mock(side_effect=[2.60, 2.59, 1.49, 1.49])

        # Account equity for PnL logging
        bot.get_account_equity = mock.Mock(return_value=10000.0)

        # submit sell order mock
        bot.submit_limit = mock.Mock(return_value=SimpleNamespace(id="sell1"))

        # Build history with a gradual rise (keeps ATR small so stop can trail up)
        df = make_df(40)
        # Smoothly ramp the last 10 closes a bit higher (e.g., +0.30 over 10 mins)
        tail = df.index[-10:]
        df.loc[tail, "close"] = np.linspace(df["close"].iloc[-11], df["close"].iloc[-11] + 0.30, 10)

        # Keep consistent OHLC around the new closes
        df["open"] = df["close"] - 0.01
        df["high"] = df["close"] + 0.02
        df["low"]  = df["close"] - 0.03

        hist = TradingBot.add_indicators(df, bot.cfg.sma_periods, bot.cfg.atr_period, bot.cfg.rsi_period)

        # 1) Update should trail the stop up
        asyncio.run(bot.trade_logic(hist))
        self.assertGreater(float(bot.trade_log_df.iloc[-1]["stop_loss"]), 1.50)
        self.assertGreaterEqual(len(bot.stop_change_log_df), 1)

        # 2) Now simulate stop-out: make current stop higher than bid
        # Reuse same hist (stop already trailed), prices set via side_effect above
        asyncio.run(bot.trade_logic(hist))
        # Should have sold and logged equity + trade
        self.assertTrue(any(bot.trade_log_df["action"] == "SELL_SL"))
        self.assertGreaterEqual(len(bot.equity_log_df), 1)
        self.assertTrue(bot.submit_limit.called)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_aggregate_bars(self, m_trading_client, m_hist_client):
        bot = TradingBot(config=self.cfg)

        t0 = datetime.now(UTC)
        # Create 3 one-minute bar objects
        def mk_bar(ts, o, h, l, c, v, tc, vw):
            return SimpleNamespace(
                symbol="XRP/USD",
                open=o, high=h, low=l, close=c,
                volume=v, trade_count=tc, vwap=vw,
                timestamp=ts,
            )

        bars = [
            mk_bar(t0, 2.0, 2.2, 1.9, 2.1, 10, 3, 2.05),
            mk_bar(t0 + timedelta(minutes=1), 2.1, 2.3, 2.0, 2.2, 12, 4, 2.15),
            mk_bar(t0 + timedelta(minutes=2), 2.2, 2.4, 2.1, 2.3, 8,  2,  2.25),
        ]

        df = asyncio.run(bot._aggregate_bars(bars))
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertAlmostEqual(row["open"], 2.0)
        self.assertAlmostEqual(row["high"], 2.4)
        self.assertAlmostEqual(row["low"], 1.9)            
        self.assertAlmostEqual(row["close"], 2.3)
        self.assertEqual(row["volume"], 30)
        self.assertEqual(row["trade_count"], 9)
        self.assertAlmostEqual(row["vwap"], 2.1433333333, places=6)

        # timestamp sanity: aggregated bar indexed by the last bar’s timestamp
        self.assertEqual(pd.to_datetime(bars[-1].timestamp), df.index[0])


class TestRunBootSequence(AsyncTestCase):
    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_API_SECRET": "secret"})
    @mock.patch(f"{TARGET}.CryptoDataStream")
    @mock.patch(f"{TARGET}.TradingStream")
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    async def test_run_primes_history_and_calls_stream(
        self, m_trading_client, m_hist_client, m_trade_stream, m_crypto_stream
    ):
        # Arrange minimal bot with temp logs dir
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp(), history_days_back=2)
        bot = TradingBot(config=cfg)

        # Prime history: return a df-like object from get_crypto_bars
        bars_obj = SimpleNamespace(df=make_df(200))
        bot.hist_client.get_crypto_bars.return_value = bars_obj

        # Patch _stream to avoid running websockets; just a noop coroutine
        async def fake_stream():
            return None

        with mock.patch.object(bot, "_stream", side_effect=fake_stream) as m_stream:
            await bot.run()

        # History computed with indicators
        self.assertIsNotNone(bot.historical_df)
        self.assertIn("RSI", bot.historical_df.columns)
        m_stream.assert_called_once()


if __name__ == "__main__":
    unittest.main()
