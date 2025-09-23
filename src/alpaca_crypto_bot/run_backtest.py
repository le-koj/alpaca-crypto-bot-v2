# Allow running this file directly: python src/alpaca_crypto_bot/run_backtest.py
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]        # project root
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpaca_crypto_bot.backtest_alpaca_crypto_bot import Backtester, BacktestConfig
from alpaca_crypto_bot.trading_bot import TradingBot, TradingBotConfig
import pandas as pd

# Get historical bars (or load from CSV)
#cfg_live = TradingBotConfig(symbol="XRP/USD")
cfg_live = TradingBotConfig(
    symbol="XRP/USD",
    log_level="INFO",
    analytics_uri="./analytics",
    enable_csv_logs=False,   # keep True if your tests expect CSVs
)
bot = TradingBot(config=cfg_live)
df = bot.get_historical_bars(cfg_live.symbol, cfg_live.history_timeframe, days_back=365)

# Configure backtest (pick ONE sizing method)
bt_cfg = BacktestConfig(
    sma_periods=[20, 50, 200],
    atr_period=14,
    rsi_period=14,
    stop_multiplier=15.0,
    risk_percentage=0.8,         # dynamic sizing: 80% of equity per trade
    analytics_uri="./analytics",  # or "s3://my-bucket/alpaca"
    # fixed_trade_size_usd=500.0, # OR fixed sizing (comment risk_percentage)
)

bt = Backtester(data=df, initial_equity=100.0, config=bt_cfg)
result = bt.run()

print(f'\n----- SUMMARY -----\n{result.summary}\n')
print(result.trades.tail())
print(result.equity_curve.tail())
