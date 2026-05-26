"""Unit tests for :class:`~alpaca_crypto_bot.trading_bot.TradingBot`.

This module exercises core trading-bot behavior without live Alpaca connectivity.
External I/O (REST clients, websockets, filesystem analytics) is replaced with
``unittest.mock`` patches so tests remain fast and deterministic.

Test layout
-----------
- :class:`TestTradingBotCore` — construction, env credentials, indicator math.
- :class:`TestTradingBotDataAccess` — historical bars and latest-quote helpers.
- :class:`TestTradingBotLogging` — optional CSV trade/equity/stop logs.
- :class:`TestTradingLogic` — entry, trailing stop, bar aggregation.
- :class:`TestRunBootSequence` — async ``run()`` startup and history priming.

Environment notes
-----------------
Tests patch ``ALPACA_API_KEY`` and ``ALPACA_SECRET_KEY`` locally. Numeric Parquet
settings (for example ``PARQUET_MAX_BUFFER_BYTES``) are still read from the process
environment if set. Avoid inline comments on the same line as numeric values in
``.env`` when using Docker ``--env-file``; restart the devcontainer or ``export``
clean values before running tests.

Example usage
-------------
Run the full module::

    pytest tests/test_alpaca_crypto_bot.py -v

Run a single test class::

    pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore -v

Run one test method::

    pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore::test_add_indicators -v

Filter by keyword::

    pytest tests/test_alpaca_crypto_bot.py -k "trailing_stop" -v

Run via unittest (module docstring compatibility)::

    python -m unittest tests.test_alpaca_crypto_bot -v
"""
from __future__ import annotations

import os
import asyncio
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from datetime import datetime, timedelta, UTC

from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
import pandas as pd
import numpy as np

from alpaca_crypto_bot import TradingBot, TradingBotConfig

TARGET = TradingBot.__module__


def make_df(n: int = 300, start: datetime | None = None) -> pd.DataFrame:
    """Build a synthetic minute OHLCV DataFrame for indicator and logic tests.

    Prices follow a linear ramp in ``close``; volume and trade counts are random
    integers. The index is a UTC-aligned ``DatetimeIndex`` at one-minute frequency.

    Args:
        n: Number of one-minute bars to generate.
        start: First bar timestamp (UTC). Defaults to ``now - n minutes``.

    Returns:
        DataFrame indexed by timestamp with columns ``open``, ``high``, ``low``,
        ``close``, ``volume``, ``trade_count``, ``vwap``, and ``symbol``.

    Example:
        >>> df = make_df(60)
        >>> df["close"].is_monotonic_increasing
        True
        >>> len(df)
        60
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
    """Base class for ``async def`` test methods on Python 3.8+.

    Subclasses use the event loop provided by :class:`unittest.IsolatedAsyncioTestCase`
    so coroutines such as ``await bot.run()`` can be exercised without manual loop
    management.

    Example:
        class MyAsyncTests(AsyncTestCase):
            async def test_coroutine(self):
                result = await some_async_fn()
                self.assertIsNone(result)
    """


class TestTradingBotCore(unittest.TestCase):
    """Tests for bot construction and pure indicator helpers.

    Alpaca REST clients are mocked; credentials come from patched environment
    variables rather than a real ``.env`` file.
    """

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_init_and_env(self, m_trading_client, m_hist_client):
        """``TradingBot`` reads API keys from the environment and builds clients.

        Verifies that :class:`~alpaca.trading.client.TradingClient` and
        :class:`~alpaca.data.historical.crypto.CryptoHistoricalDataClient` are
        constructed exactly once when keys are present in ``os.environ``.

        Args:
            m_trading_client: Mocked trading REST client class.
            m_hist_client: Mocked crypto historical data client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore::test_init_and_env -v
        """
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp())
        bot = TradingBot(config=cfg)
        self.assertIsNotNone(bot.trade_client)
        self.assertIsNotNone(bot.hist_client)
        m_trading_client.assert_called_once()
        m_hist_client.assert_called_once()

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    def test_add_indicators(self):
        """``add_indicators`` appends SMA, ATR, and RSI columns with finite tail values.

        Uses :func:`make_df` only; does not instantiate ``TradingBot``, so no
        Parquet sink or Alpaca clients are required.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore::test_add_indicators -v
        """
        df = make_df(250)
        out = TradingBot.add_indicators(
            df,
            donchian_length=20,
            atr_period=14,
            rsi_period=14,
        )
        for col in ["DC_Upper", "ATR", "RSI"]:
            self.assertIn(col, out.columns)
        self.assertTrue(np.isfinite(out["RSI"].iloc[-1]))


class TestTradingBotDataAccess(unittest.TestCase):
    """Tests for market-data helpers that wrap Alpaca historical/quote APIs.

    Each test builds a ``TradingBot`` with mocked clients and injects return values
    on ``hist_client`` method mocks.
    """

    def setUp(self) -> None:
        """Create a temporary logs directory and default :class:`TradingBotConfig`."""
        self.tmpdir = tempfile.mkdtemp()
        self.cfg = TradingBotConfig(logs_dir=self.tmpdir)

    def tearDown(self) -> None:
        """No explicit cleanup; the OS reclaims the temporary directory."""
        pass

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_get_current_price(self, m_trading_client, m_hist_client):
        """``get_current_price`` returns ask or bid from the latest quote payload.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotDataAccess::test_get_current_price -v
        """
        bot = TradingBot(config=self.cfg)
        quote = {bot.cfg.symbol: SimpleNamespace(ask_price=1.23, bid_price=1.22)}
        bot.hist_client.get_crypto_latest_quote.return_value = quote

        ask = bot.get_current_price(bot.cfg.symbol, side="ASK")
        bid = bot.get_current_price(bot.cfg.symbol, side="BID")
        self.assertEqual(ask, 1.23)
        self.assertEqual(bid, 1.22)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_get_historical_bars(self, m_trading_client, m_hist_client):
        """``get_historical_bars`` normalizes Alpaca bar responses to a DatetimeIndex.

        The mock returns an object with a ``.df`` attribute, matching the shape
        produced by ``CryptoHistoricalDataClient.get_crypto_bars``.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotDataAccess::test_get_historical_bars -v
        """
        bot = TradingBot(config=self.cfg)
        bars_obj = SimpleNamespace(df=make_df(120))
        bot.hist_client.get_crypto_bars.return_value = bars_obj

        df = bot.get_historical_bars(bot.cfg.symbol, bot.cfg.history_timeframe, days_back=3)
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertGreater(len(df), 0)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_get_historical_bars_prints_df(self, m_trading_client, m_hist_client):
        """Print the DataFrame returned by :meth:`TradingBot.get_historical_bars`.

        Uses a mocked ``get_crypto_bars`` response (no live Alpaca call). Pass
        ``-s`` to pytest so ``print`` output is visible.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run with printed output::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotDataAccess::test_get_historical_bars_prints_df -v -s
        """
        bot = TradingBot(config=self.cfg)
        bars_obj = SimpleNamespace(df=make_df(10))
        bot.hist_client.get_crypto_bars.return_value = bars_obj

        df = bot.get_historical_bars(
            bot.cfg.symbol,
            bot.cfg.history_timeframe,
            days_back=3,
        )

        print("\n----- get_historical_bars() returned DataFrame -----")
        print(f"shape: {df.shape}")
        print(f"columns: {list(df.columns)}")
        print(f"index dtype: {df.index.dtype}")
        print(df.to_string())
        print("----- end DataFrame -----\n")

        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertEqual(len(df), 10)
        expected_cols = {"open", "high", "low", "close", "volume"}
        self.assertTrue(expected_cols.issubset(df.columns))


class TestTradingBotLiveData(unittest.TestCase):
    """Live Alpaca data checks for historical bars.

    These tests are skipped unless real Alpaca credentials are available in the
    process environment.
    """

    def test_get_historical_bars_live_data(self):
        """``get_historical_bars`` returns recent OHLCV bars from Alpaca."""
        api_key = os.getenv("ALPACA_API_KEY")
        api_secret = os.getenv("ALPACA_SECRET_KEY")
        if not api_key or not api_secret:
            self.skipTest(
                "requires ALPACA_API_KEY and ALPACA_SECRET_KEY"
            )

        tmpdir = tempfile.mkdtemp()
        cfg = TradingBotConfig(
            symbol=os.getenv("ALPACA_LIVE_TEST_SYMBOL", "BTC/USD"),
            logs_dir=tmpdir,
            analytics_uri=os.path.join(tmpdir, "analytics"),
            history_timeframe = TimeFrame(amount=1, unit=TimeFrameUnit.Day),
            history_days_back=30,
        )
        clean_parquet_env = {
            "PARQUET_FLUSH_EVERY_N": "500",
            "PARQUET_FLUSH_EVERY_SECONDS": "3600",
            "PARQUET_MAX_BUFFER_BYTES": str(8 * 1024 * 1024),
            "PARQUET_RETRIES": "3",
            "PARQUET_BACKOFF_SECONDS": "0.75",
        }
        with mock.patch.dict(os.environ, clean_parquet_env):
            bot = TradingBot(api_key=api_key, api_secret=api_secret, config=cfg)

            df = bot.get_historical_bars(
                cfg.symbol,
                cfg.history_timeframe,
                days_back=cfg.history_days_back,
            )

        print("\n----- live get_historical_bars() returned DataFrame -----")
        print(f"shape: {df.shape}")
        print(f"columns: {list(df.columns)}")
        print(f"index dtype: {df.index.dtype}")
        print(df.head(10).to_string())
        print("----- end live DataFrame -----\n")

        self.assertIsInstance(df, pd.DataFrame)
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertFalse(df.empty)
        self.assertTrue(df.index.is_monotonic_increasing)

        expected_cols = ["open", "high", "low", "close", "volume"]
        self.assertTrue(set(expected_cols).issubset(df.columns))
        self.assertFalse(df[expected_cols].isna().any().any())
        self.assertTrue((df[["open", "high", "low", "close"]] > 0).all().all())
        self.assertTrue((df["volume"] >= 0).all())

        latest_ts = df.index.max()
        if latest_ts.tzinfo is None:
            latest_ts = latest_ts.tz_localize(UTC)
        else:
            latest_ts = latest_ts.tz_convert(UTC)
        self.assertGreater(latest_ts, pd.Timestamp.now(tz=UTC) - pd.Timedelta(days=2))


class TestTradingBotLogging(unittest.TestCase):
    """Tests for optional CSV logging of trades, equity, and stop-loss updates."""

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_logging_to_csv(self, m_trading_client, m_hist_client):
        """CSV log helpers append one row per event to configured paths.

        Asserts that trade, equity, and stop-change files exist and contain a single
        row after three logging calls.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingBotLogging::test_logging_to_csv -v
        """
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
    """Tests for async trade logic, trailing stops, and live bar aggregation.

    Uses short SMA/ATR/RSI periods and a low ``stop_multiplier`` so signals
    trigger on small synthetic histories from :func:`make_df`.
    """

    def setUp(self) -> None:
        """Configure a temp logs dir and aggressive indicator periods for fast signals."""
        self.tmpdir = tempfile.mkdtemp()
        self.cfg = TradingBotConfig(
            logs_dir=self.tmpdir,
            donchian_length=5,
            atr_period=3,
            rsi_period=3,
            stop_multiplier=5.0,
            adx_threshold=0.0,
            vol_surge_factor=0.0,
        )

    def _prime_history_with_bullish_indicators(self, bot: TradingBot) -> pd.DataFrame:
        """Return indicator-enriched history with a bullish tail (Donchian breakout + RSI > 50).

        Mutates the last ten closes into an uptrend so entry conditions are met
        when :meth:`TradingBot.trade_logic` runs.

        Args:
            bot: Bot instance whose config supplies Donchian/ATR/RSI parameters.

        Returns:
            DataFrame with indicator columns suitable for ``trade_logic``.

        Example:
            Used internally before ``asyncio.run(bot.trade_logic(hist))`` in entry tests.
        """
        df = make_df(60)
        # Create a clear uptrend at the tail so close breaks above DC_Upper
        df.loc[df.index[-10]:, "close"] = np.linspace(2.0, 3.0, 10)
        df["open"] = df["close"] - 0.01
        df["high"] = df["close"] + 0.02
        df["low"] = df["close"] - 0.03
        with_ind = TradingBot.add_indicators(
            df, bot.cfg.donchian_length, bot.cfg.atr_period, bot.cfg.rsi_period
        )
        return with_ind

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_entry_logic_places_order_and_logs(self, m_trading_client, m_hist_client):
        """Bullish history triggers a limit BUY, stop-loss log row, and ``submit_limit``.

        Account equity and open positions/orders are stubbed so entry preconditions
        pass without Alpaca account state.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingLogic::test_entry_logic_places_order_and_logs -v
        """
        bot = TradingBot(config=self.cfg)
        bot.get_all_positions = mock.Mock(return_value=[])
        bot.get_all_open_orders = mock.Mock(return_value=[])
        bot.get_account_equity = mock.Mock(return_value=10000.0)
        bot.get_current_price = mock.Mock(side_effect=[2.50, 2.49])
        bot.submit_limit = mock.Mock(return_value=SimpleNamespace(id="order1"))

        hist = self._prime_history_with_bullish_indicators(bot)
        asyncio.run(bot.trade_logic(hist))

        bot.submit_limit.assert_called_once()
        self.assertEqual(len(bot.trade_log_df), 1)
        self.assertIn("stop_loss", bot.trade_log_df.columns)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_trailing_stop_updates_and_stopout(self, m_trading_client, m_hist_client):
        """An open position trails the stop upward, then exits on stop-out (``SELL_SL``).

        Runs :meth:`TradingBot.trade_logic` twice: first to raise the stop on higher
        prices, second to simulate bid at or below the stop and assert a sell log.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingLogic::test_trailing_stop_updates_and_stopout -v
        """
        bot = TradingBot(config=self.cfg)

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

        pos = SimpleNamespace(symbol=bot.cfg.symbol_alt, qty="100")
        bot.get_all_positions = mock.Mock(return_value=[pos])
        bot.get_all_open_orders = mock.Mock(return_value=[])
        bot.get_current_price = mock.Mock(side_effect=[2.60, 2.59, 1.49, 1.49])
        bot.get_account_equity = mock.Mock(return_value=10000.0)
        bot.submit_limit = mock.Mock(return_value=SimpleNamespace(id="sell1"))

        df = make_df(40)
        tail = df.index[-10:]
        df.loc[tail, "close"] = np.linspace(df["close"].iloc[-11], df["close"].iloc[-11] + 0.30, 10)
        df["open"] = df["close"] - 0.01
        df["high"] = df["close"] + 0.02
        df["low"] = df["close"] - 0.03

        hist = TradingBot.add_indicators(
            df, bot.cfg.donchian_length, bot.cfg.atr_period, bot.cfg.rsi_period
        )

        asyncio.run(bot.trade_logic(hist))
        self.assertGreater(float(bot.trade_log_df.iloc[-1]["stop_loss"]), 1.50)
        self.assertGreaterEqual(len(bot.stop_change_log_df), 1)

        asyncio.run(bot.trade_logic(hist))
        self.assertTrue(any(bot.trade_log_df["action"] == "SELL_SL"))
        self.assertGreaterEqual(len(bot.equity_log_df), 1)
        self.assertTrue(bot.submit_limit.called)

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    def test_aggregate_bars(self, m_trading_client, m_hist_client):
        """``_aggregate_bars`` rolls three one-minute bars into one OHLCV row.

        Checks open/high/low/close extremes, summed volume and trade_count, VWAP,
        and that the aggregated index uses the last source bar timestamp.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestTradingLogic::test_aggregate_bars -v
        """
        bot = TradingBot(config=self.cfg)

        t0 = datetime.now(UTC)

        def mk_bar(ts, o, h, l, c, v, tc, vw):
            return SimpleNamespace(
                symbol="XRP/USD",
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
                trade_count=tc,
                vwap=vw,
                timestamp=ts,
            )

        bars = [
            mk_bar(t0, 2.0, 2.2, 1.9, 2.1, 10, 3, 2.05),
            mk_bar(t0 + timedelta(minutes=1), 2.1, 2.3, 2.0, 2.2, 12, 4, 2.15),
            mk_bar(t0 + timedelta(minutes=2), 2.2, 2.4, 2.1, 2.3, 8, 2, 2.25),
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
        self.assertEqual(pd.to_datetime(bars[-1].timestamp), df.index[0])


class TestRunBootSequence(AsyncTestCase):
    """Tests for the async startup path that primes history and enters streaming."""

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoDataStream")
    @mock.patch(f"{TARGET}.TradingStream")
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    async def test_run_primes_history_and_calls_stream(
        self, m_trading_client, m_hist_client, m_trade_stream, m_crypto_stream
    ):
        """``run`` loads historical bars with indicators and invokes ``_stream`` once.

        Websocket streams are not started; :meth:`TradingBot._stream` is patched to
        a no-op coroutine so the test finishes without network I/O.

        Args:
            m_trading_client: Mocked trading client class.
            m_hist_client: Mocked historical client class.
            m_trade_stream: Mocked trading websocket stream class.
            m_crypto_stream: Mocked crypto market data stream class.

        Example:
            Run only this test::

                pytest tests/test_alpaca_crypto_bot.py::TestRunBootSequence::test_run_primes_history_and_calls_stream -v
        """
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp(), history_days_back=2)
        bot = TradingBot(config=cfg)

        bars_obj = SimpleNamespace(df=make_df(200))
        bot.hist_client.get_crypto_bars.return_value = bars_obj

        async def fake_stream():
            return None

        with mock.patch.object(bot, "_stream", side_effect=fake_stream) as m_stream:
            await bot.run()

        self.assertIsNotNone(bot.historical_df)
        self.assertIn("RSI", bot.historical_df.columns)
        m_stream.assert_called_once()


class TestTradingBotPhase4(AsyncTestCase):
    """Tests for Phase 4: Bounded historical buffer and incremental indicators."""

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoDataStream")
    @mock.patch(f"{TARGET}.TradingStream")
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    async def test_bounded_historical_df_cap(
        self, m_trading_client, m_hist_client, m_trade_stream, m_crypto_stream
    ):
        """Verify that self.historical_df caps at 1000 rows and older rows slide off."""
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp())
        bot = TradingBot(config=cfg)

        # Create a series of 1050 bars
        dates = pd.date_range(start="2026-01-01", periods=1050, freq="3min", tz=UTC)
        df_full = pd.DataFrame(index=dates)
        df_full["open"] = np.linspace(10.0, 20.0, 1050)
        df_full["high"] = df_full["open"] + 0.1
        df_full["low"] = df_full["open"] - 0.1
        df_full["close"] = df_full["open"] + 0.05
        df_full["volume"] = 100.0
        df_full["symbol"] = cfg.symbol

        # Feed the first 999 bars one by one
        for i in range(999):
            row_df = df_full.iloc[[i]]
            await bot._update_history(row_df)
        self.assertEqual(len(bot.historical_df), 999)

        # Feed 1000th bar -> length is 1000
        await bot._update_history(df_full.iloc[[999]])
        self.assertEqual(len(bot.historical_df), 1000)

        # Feed 1001st bar -> length remains 1000, first bar is discarded
        await bot._update_history(df_full.iloc[[1000]])
        self.assertEqual(len(bot.historical_df), 1000)
        self.assertEqual(bot.historical_df.index[0], dates[1])
        self.assertEqual(bot.historical_df.index[-1], dates[1000])

    @mock.patch.dict(os.environ, {"ALPACA_API_KEY": "key", "ALPACA_SECRET_KEY": "secret"})
    @mock.patch(f"{TARGET}.CryptoDataStream")
    @mock.patch(f"{TARGET}.TradingStream")
    @mock.patch(f"{TARGET}.CryptoHistoricalDataClient")
    @mock.patch(f"{TARGET}.TradingClient")
    async def test_incremental_indicator_identity(
        self, m_trading_client, m_hist_client, m_trade_stream, m_crypto_stream
    ):
        """Verify that incremental indicators match full computation identically."""
        cfg = TradingBotConfig(logs_dir=tempfile.mkdtemp())
        bot = TradingBot(config=cfg)

        # Create 1010 bars of data
        dates = pd.date_range(start="2026-01-01", periods=1010, freq="3min", tz=UTC)
        df_full = pd.DataFrame(index=dates)
        df_full["close"] = 10.0 + np.sin(np.linspace(0, 50, 1010)) * 2.0
        df_full["open"] = df_full["close"]
        df_full["high"] = df_full["close"] + 0.1
        df_full["low"] = df_full["close"] - 0.1
        df_full["volume"] = 100.0 + np.cos(np.linspace(0, 50, 1010)) * 20.0
        df_full["symbol"] = cfg.symbol

        # Compute full indicators on the entire 1010 rows
        expected_df = bot.add_indicators(
            df_full,
            donchian_length=cfg.donchian_length,
            atr_period=cfg.atr_period,
            rsi_period=cfg.rsi_period,
        )

        # Seed the bot's history with the first 1000 rows, calculated fully
        first_1000 = df_full.iloc[:1000].copy()
        bot.historical_df = bot.add_indicators(
            first_1000,
            donchian_length=cfg.donchian_length,
            atr_period=cfg.atr_period,
            rsi_period=cfg.rsi_period,
        )

        # Feed the remaining 10 rows one-by-one through the incremental engine
        for i in range(1000, 1010):
            row_df = df_full.iloc[[i]].copy()
            await bot._update_history(row_df)

        indicator_cols = [
            "DC_Upper",
            "ATR",
            "RSI",
            "ADX_14",
            "Vol_SMA_20",
            "ATR_Percentile",
        ]

        expected_slice = expected_df.iloc[10:1010]
        bot_slice = bot.historical_df

        self.assertTrue(expected_slice.index.equals(bot_slice.index))

        # Check values with a strict floating point tolerance of 1e-5 (accounting for Wilder's warmup decay)
        for col in indicator_cols:
            expected_vals = expected_slice[col].values
            bot_vals = bot_slice[col].values
            np.testing.assert_allclose(
                bot_vals,
                expected_vals,
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"Discrepancy found in column {col}"
            )


if __name__ == "__main__":
    unittest.main()
