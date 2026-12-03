import os, json, time
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo
import requests
import pandas as pd

NY = ZoneInfo("America/New_York")
DATA_URL = "https://data.alpaca.markets/v2"
TELEGRAM_URL = "https://api.telegram.org"

# Starter universe only. Edit symbols.txt to add/remove tickers.
def load_symbols():
    with open("symbols.txt", encoding="utf-8") as f:
        return [x.strip().upper() for x in f if x.strip() and not x.startswith("#")]

def alpaca_get(path, params):
    headers = {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"],
    }
    r = requests.get(DATA_URL + path, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def get_bars(symbol, timeframe, start, end, limit=1000):
    data = alpaca_get(f"/stocks/{symbol}/bars", {
        "timeframe": timeframe, "start": start.isoformat(),
        "end": end.isoformat(), "limit": limit, "adjustment": "split",
        "feed": os.getenv("ALPACA_DATA_FEED", "iex"),
    })
    return pd.DataFrame(data.get("bars", []))

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))

def send_telegram(message):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"{TELEGRAM_URL}/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": message},
                      timeout=20)
    r.raise_for_status()

def load_state():
    try:
        with open("data/alert_state.json", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_state(state):
    os.makedirs("data", exist_ok=True)
    with open("data/alert_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def evaluate(symbol, now):
    start = now - timedelta(days=100)
    daily = get_bars(symbol, "1Day", start, now + timedelta(minutes=1), 100)
    if len(daily) < 55:
        return None
    daily = daily.sort_values("t").reset_index(drop=True)
    close = daily["c"].astype(float)
    volume = daily["v"].astype(float)
    last = float(close.iloc[-1])
    high20 = float(daily["h"].astype(float).iloc[-21:-1].max())
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1])
    current_rsi = float(rsi(close).iloc[-1])
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    bullish_macd = float(macd.iloc[-1]) > float(signal.iloc[-1])

    # Estimate today's relative volume against expected volume by this time of day.
    day_start = now.replace(hour=9, minute=30, second=0, microsecond=0)
    elapsed = max(5, min(390, (now - day_start).total_seconds() / 60))
    intraday = get_bars(symbol, "5Min", day_start - timedelta(minutes=5), now + timedelta(minutes=1), 1000)
    if intraday.empty:
        return None
    intraday["t"] = pd.to_datetime(intraday["t"], utc=True).dt.tz_convert(NY)
    today_vol = float(intraday["v"].astype(float).sum())
    avg_daily_vol = float(volume.iloc[-21:-1].mean())
    expected_vol = avg_daily_vol * (elapsed / 390)
    rel_vol = today_vol / expected_vol if expected_vol > 0 else 0

    # Relative strength: 20-session return vs SPY.
    spy = get_bars("SPY", "1Day", start, now + timedelta(minutes=1), 100)
    if len(spy) < 22:
        return None
    spy_close = spy.sort_values("t")["c"].astype(float)
    stock_return = last / float(close.iloc[-21]) - 1
    spy_return = float(spy_close.iloc[-1]) / float(spy_close.iloc[-21]) - 1
    relative_strength = stock_return > spy_return

    # Short-term momentum: latest close above the close 5 sessions ago.
    momentum = last > float(close.iloc[-6])
    near_high = last >= high20 * 0.99
    above_averages = last > ma20 and last > ma50
    rsi_ok = 55 <= current_rsi <= 70

    checks = [near_high, rel_vol >= 1.5, above_averages, rsi_ok,
              bullish_macd, relative_strength, momentum]
    score = sum(checks)
    if score < 6:
        return None

    return {
        "symbol": symbol, "price": last, "rsi": current_rsi,
        "rel_vol": rel_vol, "score": score, "high20": high20,
        "conditions": checks,
    }

def main():
    now = datetime.now(NY)
    if now.weekday() >= 5 or not (dtime(9, 30) <= now.time() <= dtime(16, 0)):
        print("Outside regular US market hours; exiting.")
        return
    state = load_state()
    today = now.strftime("%Y-%m-%d")
    for symbol in load_symbols():
        try:
            result = evaluate(symbol, now)
            if not result:
                continue
            key = f"{today}:{symbol}"
            if key in state:
                continue
            msg = (
                f"🚨 STRONG EARLY BREAKOUT SETUP: {symbol}\n"
                f"Price: ${result['price']:.2f}\n"
                f"20-day high: ${result['high20']:.2f}\n"
                f"Relative volume: {result['rel_vol']:.2f}x\n"
                f"RSI: {result['rsi']:.1f}\n"
                f"Conditions met: {result['score']}/7\n\n"
                "Research alert only — not a trade instruction. Verify the data and risk."
            )
            send_telegram(msg)
            state[key] = now.isoformat()
            print(f"Alert sent: {symbol}")
            time.sleep(0.25)
        except Exception as exc:
            print(f"{symbol}: {type(exc).__name__}: {exc}")
    save_state(state)

if __name__ == "__main__":
    main()
