# Allow running this file directly: python src/alpaca_crypto_bot/run_backtest.py
import os, sys
import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]        # project root

# Load .env file manually if it exists
env_file = ROOT / ".env"
if env_file.exists():
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'").strip('"')
                os.environ[k] = v

SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpaca_crypto_bot.backtest_alpaca_crypto_bot import Backtester, BacktestConfig
from alpaca_crypto_bot.trading_bot import TradingBot, TradingBotConfig
import pandas as pd

def main():
    # Set logging level to WARNING to silence verbose logs and speed up backtest
    from alpaca_crypto_bot.logging_setup import LOG
    import logging
    LOG.setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run historical backtest for Alpaca Crypto Bot.")
    parser.add_argument("--ticker", type=str, default="SOL/USD", help="Symbol to backtest (e.g. SOL/USD, XRP/USD)")
    parser.add_argument("--days-back", type=int, default=365, help="Number of days of history to download")
    parser.add_argument("--initial-equity", type=float, default=100.0, help="Initial account equity")
    parser.add_argument("--donchian-length", type=int, default=20, help="Donchian Channel lookback window (default: 20)")
    parser.add_argument(
        "--parquet-naming",
        type=str,
        choices=["uuid", "timestamp", "timestamp_counter"],
        default="timestamp_counter",
        help="Filename naming scheme for Parquet sinks (uuid, timestamp, or timestamp_counter)"
    )
    parser.add_argument(
        "--clear-analytics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear existing backtest Parquet files for the symbol before running"
    )
    args = parser.parse_args()

    # Get historical bars (or load from CSV)
    cfg_live = TradingBotConfig(
        symbol=args.ticker,
        log_level="WARNING",
        analytics_uri="./analytics",
        enable_csv_logs=False,   # keep True if your tests expect CSVs
    )
    bot = TradingBot(config=cfg_live)
    df = bot.get_historical_bars(cfg_live.symbol, cfg_live.history_timeframe, days_back=args.days_back)

    bt_cfg = BacktestConfig(
        donchian_length=args.donchian_length,
        atr_period=14,
        rsi_period=14,
        risk_percentage=0.80,         # dynamic sizing: 0.1% of equity per trade (matches live default)
        require_adx=True,
        adx_threshold=30.0,
        require_volume=True,
        vol_surge_factor=1.2,
        cooldown_bars=20,
        analytics_uri="./analytics",  # or "s3://my-bucket/alpaca"
        parquet_naming=args.parquet_naming,
        clear_analytics=args.clear_analytics,
    )

    bt = Backtester(data=df, initial_equity=args.initial_equity, config=bt_cfg)
    result = bt.run()

    print(f'\n----- SUMMARY -----\n{result.summary}\n')
    print(result.trades.tail())
    print(result.equity_curve.tail())

if __name__ == "__main__":
    main()
