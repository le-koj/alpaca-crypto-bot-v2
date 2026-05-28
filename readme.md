# Alpaca Crypto Bot

An algorithmic crypto trading bot built with the Alpaca API for live and paper trading, accompanied by an offline backtesting engine.

## 📈 Strategy & Core Logic

The bot implements a **Donchian Channel Breakout with an Average True Range (ATR) Trailing Stop-Loss** strategy. 

### 1. Market Data & Aggregation
* **Live Streaming:** Streams 1-minute crypto bars via Alpaca's WebSocket (`CryptoDataStream`).
* **Aggregation:** Aggregates 1-minute bars into synthetic $N$-minute candles (configured via `BAR_GROUP_MINUTES`, default: `3` minutes).
* **Warmup:** Primes history at startup by downloading historical bars for the past year (configured via `history_days_back`, default: `365` days).

### 2. Entry Conditions
To open a new long position, the bot must satisfy all three gates simultaneously:
* **Gate 1 (Donchian Breakout + RSI Momentum):** The current bar's close price must break above the prior bar's Donchian Channel Upper band (default lookback: `20` bars), and the Relative Strength Index (RSI, default: `14` bars) must be strictly greater than `50`.
* **Gate 2 (Trend Strength Filter):** The Average Directional Index (ADX, default: `14` bars) must be strictly greater than `adx_threshold` (default: `25.0`).
* **Gate 3 (Volume Surge Confirmation):** The current bar's volume must exceed the volume Simple Moving Average (SMA, default: `20` bars) multiplied by `vol_surge_factor` (default: `1.5`).

### 3. Position Sizing & Risk Management
* **Dynamic Sizing:** Position size is derived from the account's total equity multiplied by `risk_percentage` (default: `0.001` or `0.1%`).
* **Asset Precision:** Queries the Alpaca API dynamically to determine the asset's minimum trade increment (`min_trade_increment`) to size the BUY order accurately.
* **Adaptive ATR Stop:** On entry, the trailing stop is set to:
  $$\text{Stop} = \text{Entry Price} - (\text{Multiplier} \times \text{ATR})$$
  The multiplier is selected dynamically based on the rolling 100-bar percentile rank of the ATR (`ATR_Percentile`):
  * Low Volatility (`ATR_Percentile` < 30.0): **2.5x** ATR
  * Normal Volatility (`ATR_Percentile` 30.0 to 70.0): **3.5x** ATR
  * High Volatility (`ATR_Percentile` > 70.0): **5.0x** ATR
  * Default (if percentile is unavailable): **3.5x** ATR

### 4. Exit Rules & Trailing Stop Scaling
* **Partial Take Profit 1 (TP1):** When the price rises by `+1R` (where $R = \text{Entry Price} - \text{Initial Stop}$), the bot sells **33%** of the initial quantity and raises the trailing stop to the entry price (breakeven).
* **Partial Take Profit 2 (TP2):** When the price rises by `+2R`, the bot sells another **33%** of the initial quantity and resumes trailing stop calculations using the adaptive multiplier.
* **Trailing Stop Execution:** For the remaining position (or before TP1/after TP2), the stop trails upward if the candidate stop ($\text{close} - \text{Multiplier} \times \text{ATR}$) exceeds the current stop. If the bid price drops to or below the active stop, the remaining position is sold.
* **Cooldown Period:** After a stop-out, the bot enters a cooldown state for `cooldown_bars` (default: `20` bars), during which no new entry signals are evaluated.

### 5. Circuit Breakers
To prevent catastrophic losses, the bot monitors realized account equity at each bar:
* **Global Drawdown CB:** Closes all open positions and halts trading permanently if equity drops by more than `max_drawdown_limit` (default: `20%`) from its peak level.
* **24-Hour Drawdown CB:** Closes all open positions and halts trading permanently if equity drops by more than `max_drawdown_24h_limit` (default: `10%`) from its peak level within the last 24 hours.

### 6. State Restoration
If restarted with an open position, the bot automatically loads the trade and stop-change CSV logs to restore entry price, initial quantity, initial stop, and take-profit status. It also synchronizes the trailing stop to the last recorded value in the logs.

---

## 📂 Project Structure

```
.
├── .devcontainer/                    # VS Code Dev Container configuration
│   └── devcontainer.json
├── src/
│   └── alpaca_crypto_bot/
│       ├── __init__.py               # Exports core classes and logging tools
│       ├── trading_bot.py            # Live trading engine & config
│       ├── backtest_alpaca_crypto_bot.py # Offline backtesting engine
│       ├── generate_hist_data.py     # Utility to download/save historical CSVs
│       ├── logging_setup.py          # Structured JSON logging
│       ├── parquet_sink.py           # Date/Symbol partitioned Parquet writer
│       └── run_backtest.py           # CLI wrapper to execute backtests
├── tests/
│   ├── test_alpaca_crypto_bot.py     # Unit tests for the trading bot core
│   └── test_backtest_alpaca_crypto_bot.py # Unit tests for the backtester
├── .env                              # Environment variable configuration
├── .gitignore
├── pytest.ini                         # Pytest configuration
├── readme.md                         # Project documentation
└── requirements.txt                  # Python dependencies
```

---

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/le-koj/alpaca-crypto-bot-v2.git
   cd alpaca-crypto-bot-v2
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🔑 Configuration & Environment Variables

Configure the application by creating a `.env` file in the root directory.

> [!IMPORTANT]
> The codebase reads **`ALPACA_SECRET_KEY`** from the environment to authenticate with the Alpaca API, while standard documentation or exceptions might reference `ALPACA_API_SECRET`. Be sure to set `ALPACA_SECRET_KEY` in your environment.

### Required API Settings
```bash
export ALPACA_API_KEY="your-key"
export ALPACA_SECRET_KEY="your-secret"
```

### Logging & Diagnostics
```bash
export ENV="dev"                       # dev | staging | production
export APP_VERSION="0.1.0"
export LOG_LEVEL="INFO"                # DEBUG | INFO | WARNING | ERROR
export LOG_FILE="./logs/app.jsonl"     # If set, duplicates JSON logs to this file (with midnight rotation)
```

### Strategy Parameters (Optional)
```bash
export BAR_GROUP_MINUTES=15            # Interval for bar aggregation (default: 3)
```

### Parquet Analytics Configuration
The transactional data is buffered in memory and written using atomic local writes or S3 upload.
```bash
export LOCAL_ANALYTICS_URI="./analytics" # Base path for Parquet files (can be local or s3://bucket/prefix)
export PARQUET_COMPRESSION="zstd"      # Parquet compression format (default: zstd)
export PARQUET_FLUSH_EVERY_N=500       # Flush memory buffer every N rows (default: 500)
export PARQUET_FLUSH_EVERY_SECONDS=3600 # Flush memory buffer after N seconds (default: 3600, set to 0 to disable time-based flush)
export PARQUET_MAX_BUFFER_BYTES=8388608 # Maximum buffer size in bytes before flushing (default: 8MB)
export PARQUET_RETRIES=3               # Number of retries on write failure (default: 3)
export PARQUET_BACKOFF_SECONDS=0.75    # Initial backoff delay for retries (default: 0.75)
```

---

## ▶️ Running the Bot

### Run Live/Paper Trading Bot
Ensure environment variables (or `.env` file) are loaded, then execute:
```bash
PYTHONPATH=src python src/alpaca_crypto_bot/trading_bot.py
```

*Note: The bot runs streams in background threads, queries historical data, computes indicators, aggregates 1-minute bars, executes trading policy, and logs all state to standard output as structured JSON objects.*

### Generate Historical Data CSVs
Use this utility script to download normalized historical bars and precomputed indicators as CSVs without launching trading or stream listeners:
```bash
PYTHONPATH=src python src/alpaca_crypto_bot/generate_hist_data.py
```
Output files will be written to `logs/historical_data/`.

---

## 📊 Backtesting

Run the offline simulation engine on historical bars to validate the strategy logic:
```bash
PYTHONPATH=src python src/alpaca_crypto_bot/run_backtest.py --ticker SOL/USD --days-back 365 --initial-equity 100.0
```

### CLI Arguments:
* `--ticker`: The crypto asset pair to run the backtest against (default: `SOL/USD`).
* `--days-back`: The size of the historical window in days (default: `365`).
* `--initial-equity`: Starting account equity in USD (default: `100.0`).
* `--donchian-length`: The lookback window length for the Donchian Channel breakout (default: `20`).

### Scripting Snippet:
```python
import pandas as pd
from alpaca_crypto_bot import Backtester, BacktestConfig, TradingBot, TradingBotConfig

# 1. Fetch historical bars via the live TradingBot
cfg_live = TradingBotConfig(symbol="XRP/USD")
bot = TradingBot(config=cfg_live)
df = bot.get_historical_bars(cfg_live.symbol, cfg_live.history_timeframe, days_back=365)

# 2. Configure the backtester
bt_cfg = BacktestConfig(
    donchian_length=20,
    atr_period=14,
    rsi_period=14,
    stop_multiplier=15.0,
    risk_percentage=0.001,             # Risk 0.1% of equity per trade
    # fixed_trade_size_usd=500.0,      # Alternative: fixed USD size
    require_rsi=True,
    require_adx=True,
    adx_threshold=25.0,
    require_volume=True,
    vol_surge_factor=1.5,
    cooldown_bars=20,
    analytics_uri="./analytics"
)

# 3. Run the backtest
bt = Backtester(data=df, initial_equity=1000.0, config=bt_cfg)
result = bt.run()

print(result.summary)
print(result.trades.tail())
```

---

## 🧪 Testing

The project uses `pytest` for unit and integration testing. Since `pythonpath = src` is configured in `pytest.ini`, you can run tests from the root directory:

```bash
# Run all tests
pytest -v

# Run only bot core tests
pytest tests/test_alpaca_crypto_bot.py -v

# Run only backtester tests
pytest tests/test_backtest_alpaca_crypto_bot.py -v

# Run a specific test
pytest tests/test_backtest_alpaca_crypto_bot.py::TestBacktesterLogic::test_entry_and_stopout_with_trailing_stop -v
```

---

## 📈 Logging & Analytics Sinks

The system routes logs and transaction analytics to three sinks:

### 1. Structured JSON Logs (Stdout)
Logs are emitted as single-line JSON objects, making them compatible with cloud logging providers (such as Render, AWS CloudWatch, Datadog). 
*Formatter Output Example:*
```json
{"ts":"2026-05-28T17:02:49.123456+00:00","level":"info","event":"trade_event","app":"alpaca-crypto-bot","env":"dev","version":"0.1.0","action":"BUY","symbol":"XRP/USD","price":2.15,"quantity":100.0,"stop_loss":1.90}
```

### 2. CSV Logs (Optional, Development Mode)
When `enable_csv_logs` is enabled in `TradingBotConfig` (default: `True`), records are appended to local CSV tables in the configured `logs_dir`:
* `live_trade_log.csv`
* `live_stoploss_change_log.csv`
* `live_equity_log.csv`

### 3. Date & Symbol Partitioned Parquet Analytics
The bot uses `SafeBufferedParquetSink` to buffer and write transaction events asynchronously. The files are written under the configured `analytics_uri` with the following partitioning hierarchy:
```
{analytics_uri}/
  ├── trades/
  │   └── symbol={symbol}/
  │       └── dt=YYYY-MM-DD/
  │           └── {uuid}.parquet
  ├── equity/
  │   └── symbol={symbol}/
  │       └── dt=YYYY-MM-DD/
  │           └── {uuid}.parquet
  ├── stop_updates/
  │   └── symbol={symbol}/
  │       └── dt=YYYY-MM-DD/
  │           └── {uuid}.parquet
  ├── bt_trades/
  │   └── symbol={symbol}/
  │       └── dt=YYYY-MM-DD/
  │           └── {uuid}.parquet
  └── bt_equity/
      └── symbol={symbol}/
          └── dt=YYYY-MM-DD/
              └── {uuid}.parquet
```

---

## 🚀 Deployment on Render

This project is best deployed as a **Background Worker**.

1. Create a new service on Render.
2. Select **Background Worker** as the service type.
3. Configure the build command and environment.
4. Set the **Start Command** to:
   ```bash
   PYTHONPATH=src python src/alpaca_crypto_bot/trading_bot.py
   ```
5. Add the required environment variables (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ENV`, `APP_VERSION`, `LOCAL_ANALYTICS_URI`).

---

## ⚠️ Disclaimers

This project is for educational purposes only. Use at your own risk. Past performance in backtests does not guarantee future returns. Always run in paper trading mode before considering live deployment.

---

## 📜 License

MIT License © 2026 Kwadwo Amoako