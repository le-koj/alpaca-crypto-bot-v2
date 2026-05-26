Alpaca Crypto Bot

An algorithmic crypto trading bot built with the Alpaca API
 for live and paper trading.
Features include:

📈 Donchian Channel Breakout / ATR / RSI strategy with trailing stop-loss (powered by `pandas-ta` standard calculations).

🪙 Paper trading (safe by default) or live trading with real Alpaca accounts.

🧪 Backtesting engine (Backtester) for validating strategies offline.

🪵 Structured JSON logging with analytics sinks (CSV + Parquet, S3-ready).

🔄 Continuous streaming with auto bar aggregation.

🛠 Dev Container for consistent, reproducible development.

📂 Project Structure
.
├── .devcontainer/                 # VS Code / Dev Container config
│   └── devcontainer.json
├── src/
│   └── alpaca_crypto_bot/
│       ├── __init__.py
│       ├── trading_bot.py
│       ├── backtest_alpaca_crypto_bot.py
│       ├── logging_setup.py
│       ├── parquet_sink.py
│       └── run_backtest.py
├── tests/
│   └── test_*.py
├── requirements.txt
├── .gitignore
└── README.md

⚙️ Installation
git clone https://github.com/le-koj/alpaca-crypto-bot-v2.git
cd alpaca-crypto-bot-v2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

🛠 Dev Container Setup

This repo includes a VS Code Dev Container configuration (.devcontainer/).
It ensures consistent Python, dependencies, and extensions across all environments.

Run inside Dev Container

Install VS Code
 + Dev Containers extension
.

Open the project in VS Code.

When prompted: “Reopen in Container”.

The container will:

Build a reproducible environment with Python 3.14.

Install dependencies from requirements.txt.

Mount your repo for development and testing.

🔑 Environment Variables

Set these before running (via .env file, Render dashboard, or export):

export ALPACA_API_KEY="your-key"
export ALPACA_API_SECRET="your-secret"
export ENV="staging"                  # dev | staging | prod
export APP_VERSION="0.1.0"
export LOG_LEVEL="INFO"
export ENABLE_CSV_LOGS="false"
export ANALYTICS_URI="./analytics"

▶️ Running the Bot
python src/alpaca_crypto_bot/trading_bot.py


The bot:

Loads historical bars.

Adds indicators (Donchian Channel, ATR, RSI, ADX).

Streams live bars, aggregates into 3-min candles.

Executes trades with stop-loss logic.

Logs trades, equity, and stop changes to JSON + Parquet.

📊 Backtesting

Run the backtester on historical bars. The script supports command-line arguments to customize your simulation:

```bash
python src/alpaca_crypto_bot/run_backtest.py --ticker SOL/USD --days-back 365 --initial-equity 100.0
```

Available CLI Options:
* `--ticker`: The crypto asset pair to run the backtest against (default: `SOL/USD`).
* `--days-back`: The historical window size in days (default: `365`).
* `--initial-equity`: Starting account equity in USD (default: `100.0`).
* `--donchian-length`: The lookback window length for the Donchian Channel breakout (default: `20`).

Example snippet:

from alpaca_crypto_bot.backtest_alpaca_crypto_bot import Backtester, BacktestConfig
from alpaca_crypto_bot.trading_bot import TradingBot, TradingBotConfig

cfg = TradingBotConfig(symbol="XRP/USD")
bot = TradingBot(config=cfg)
df = bot.get_historical_bars(cfg.symbol, cfg.history_timeframe, days_back=365)

bt_cfg = BacktestConfig(fixed_trade_size_usd=500.0, stop_multiplier=10.0, donchian_length=20)
bt = Backtester(data=df, initial_equity=1000.0, config=bt_cfg)
result = bt.run()

print(result.summary)
print(result.trades.tail())

🧪 Testing

Run the full test suite:

pytest -q

# All tests in one class
pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore -v

# One specific test
pytest tests/test_alpaca_crypto_bot.py::TestTradingBotCore::test_init_and_env -v


Tests include:

Trading bot core logic

Indicator calculations

Backtest entry/exit conditions

Logging and Parquet sink

🚀 Deployment on Render

This project is best deployed as a Background Worker.

1. Push to GitHub
git init
git remote add origin https://github.com/<user>/<repo>.git
git add -A
git commit -m "init: trading bot with backtester"
git push -u origin main

2. Create Render Service

Service type: Background Worker

Start command:

python -m alpaca_crypto_bot.trading_bot


Set environment variables (see above).

3. Monitor Logs

Render will capture all JSON logs. You can also tail them locally if running directly.

📈 Logging & Analytics

Structured logs: JSON via logging_setup.py

Analytics sink:

Local: ./analytics/ (Parquet files partitioned by date)

S3: s3://your-bucket/analytics/

Example Parquet layout:

analytics/
  trade/dt=2025-09-21/1234abcd.parquet
  equity/dt=2025-09-21/5678efgh.parquet

⚠️ Disclaimers

This project is for educational purposes. Use at your own risk.

Past performance in backtests does not guarantee future returns.

Always run in paper mode before considering live deployment.

📜 License

MIT License © 2025 Kwadwo Amoako