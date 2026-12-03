# Early Breakout Scanner V1

A Python/GitHub Actions **alerts-only** stock watchlist scanner. It does not place trades.

## What it checks

A ticker qualifies when at least **6 of these 7** checks pass:

1. Price is within 1% of the previous 20 completed daily bars' high.
2. Estimated relative volume is at least 1.5x.
3. Price is above its 20-day and 50-day simple moving averages.
4. RSI(14) is between 55 and 70.
5. MACD is above its signal line.
6. Its 20-session return is greater than SPY's.
7. Price is above its close from five sessions earlier.

The alert threshold is deliberately strict. This is an experimental screen, not a validated strategy or a recommendation to buy.

## Setup

### 1. Create/prepare credentials

- Create an Alpaca account and generate an API key/secret for market data.
- In Telegram, create a bot with `@BotFather`.
- Open your bot and press **Start**.
- Get your numeric chat ID (for example, using `@userinfobot`).

**Security:** Never put API keys or Telegram tokens in source files, screenshots, chat messages, or commits. If a token was exposed, revoke it with BotFather and create a replacement.

### 2. Stock universe

The project now includes `refresh_universe.py`, which retrieves current S&P 500 and Nasdaq-100 constituent tables and merges them into `symbols.txt` (duplicates removed). GitHub Actions refreshes this list before each scan. This uses public constituent pages and can fail if those pages change format; the script refuses to overwrite the existing list if it cannot find a sufficiently complete ticker set.

The combined universe is approximately 500–600 unique symbols, depending on index membership and overlap. It is **not** every stock listed on Nasdaq.

### 3. Upload this project to GitHub

1. Download and extract the ZIP.
2. Create a new GitHub repository.
3. Upload the extracted files and folders, preserving `.github/workflows/scanner.yml`.
4. In the repository, open **Settings → Secrets and variables → Actions → New repository secret**.
5. Add these secrets exactly:

| Secret name | Value |
|---|---|
| `ALPACA_API_KEY` | Alpaca API key |
| `ALPACA_SECRET_KEY` | Alpaca API secret |
| `TELEGRAM_BOT_TOKEN` | Newly generated Telegram bot token |
| `TELEGRAM_CHAT_ID` | Your numeric Telegram chat ID |

Optional: add `ALPACA_DATA_FEED` with value `iex` or `sip`, depending on the feed your Alpaca plan supports. If omitted, the scanner defaults to `iex`.

### 4. Run a test

- Open the repository's **Actions** tab.
- Select **Early Breakout Scanner**.
- Choose **Run workflow**.
- Open the run and inspect its logs.
- If a qualifying ticker is found, the bot sends a Telegram message.

If there are no qualifying tickers, no alert is expected. Check the logs for data/API errors.

## Important limitations

- GitHub scheduled workflows are best-effort; a five-minute schedule is not guaranteed to start exactly on time.
- The script checks the US regular session using New York time and skips weekends.
- Alpaca feed access, historical data availability, and API limits depend on your account/subscription.
- Relative volume is an estimate: current session volume is compared with average daily volume scaled by the fraction of the session elapsed. It is not a same-time-of-day historical RVOL calculation.
- The watchlist is the combined S&P 500 + Nasdaq-100, not every Nasdaq-listed company. The list refreshes before each scheduled scan.
- The scanner evaluates completed daily bars plus current intraday volume. Indicators may change as the session progresses.
- State is committed to the repository to avoid repeat alerts for the same ticker on the same date. Do not manually edit the state file unless you intend to reset alerts.
- This project has not been backtested or validated for profitability. Alerts can be false positives, delayed, incomplete, or based on imperfect data. Paper-test and independently verify all information.

## Troubleshooting

- **Telegram messages fail:** confirm you pressed Start on your bot, and check the bot token and chat ID secrets.
- **401/403 from Alpaca:** check the key pair and data-feed entitlement.
- **No alerts:** this can be normal; the scanner requires at least 6 of 7 conditions.
- **Workflow doesn't run every five minutes:** GitHub schedules are best-effort and can be delayed, especially under load.

## Files

- `scanner.py` — scanner logic
- `symbols.txt` — generated combined ticker universe
- `refresh_universe.py` — refreshes S&P 500 + Nasdaq-100 constituents
- `.github/workflows/scanner.yml` — five-minute GitHub Actions schedule
- `data/alert_state.json` — duplicate-alert tracking


**Capacity note:** The current scanner fetches data ticker-by-ticker. A 500+ ticker universe may exceed a five-minute GitHub Actions run or market-data API limits. Treat the expanded list as a watchlist expansion, not a guarantee that every symbol is fully scanned every five minutes; batching and performance optimization should be the next engineering step.
