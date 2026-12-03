import math
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Breakout Scout", page_icon="📈", layout="wide")
st.title("📈 Breakout Scout")
st.caption("Pre-breakout swing-trading research scanner · 2–20 trading-day horizon · Signals only; no broker connection or automatic orders.")

# ----------------------------- Data helpers -----------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def load_universe():
    headers = {"User-Agent": "Mozilla/5.0"}
    sp = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", storage_options=headers)[0]["Symbol"].tolist()
    ndx_tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100", storage_options=headers)
    ndx = []
    for table in ndx_tables:
        cols = [str(c).strip().lower() for c in table.columns]
        for key in ("ticker", "symbol"):
            if key in cols:
                ndx = table.iloc[:, cols.index(key)].astype(str).tolist()
                break
        if ndx:
            break
    return sorted({str(x).strip().replace(".", "-") for x in sp + ndx if str(x).strip()})

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(symbols, period="3y"):
    if not symbols:
        return {}
    raw = yf.download(
        tickers=symbols, period=period, interval="1d", auto_adjust=True,
        group_by="ticker", progress=False, threads=True, actions=False
    )
    out = {}
    for symbol in symbols:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if symbol in raw.columns.get_level_values(0):
                    frame = raw[symbol].copy()
                elif symbol in raw.columns.get_level_values(-1):
                    frame = raw.xs(symbol, axis=1, level=-1).copy()
                else:
                    continue
            else:
                if len(symbols) != 1:
                    continue
                frame = raw.copy()
            frame.columns = [str(c).title() for c in frame.columns]
            required = ["Open", "High", "Low", "Close", "Volume"]
            if all(c in frame.columns for c in required):
                frame = frame[required].dropna(subset=["Open", "High", "Low", "Close"])
                if len(frame) >= 220:
                    out[symbol] = frame
        except Exception:
            continue
    return out

@st.cache_data(ttl=900, show_spinner=False)
def download_benchmark(period="3y"):
    try:
        d = yf.Ticker("SPY").history(period=period, interval="1d", auto_adjust=True)
        return d["Close"].dropna() if not d.empty else pd.Series(dtype=float)
    except Exception:
        return pd.Series(dtype=float)

# ----------------------------- Indicators -----------------------------
def rsi_calc(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def build_features(hist, benchmark):
    d = hist.copy().sort_index()
    close, high, low, open_, volume = d.Close, d.High, d.Low, d.Open, d.Volume
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_pct = atr / close
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = rsi_calc(close)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    bb_width = (4 * std) / mid.replace(0, np.nan)
    bb_percentile = bb_width.rolling(120, min_periods=60).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    atr_ratio = atr_pct / atr_pct.rolling(20).mean()

    prior_high20 = high.shift(1).rolling(20).max()
    prior_high55 = high.shift(1).rolling(55).max()
    low10 = low.rolling(10).min()
    low10_prev = low10.shift(5)
    higher_lows = low10 > low10_prev
    dist_resistance = (prior_high20 - close) / close

    vol20 = volume.shift(1).rolling(20).mean()
    vol5 = volume.shift(1).rolling(5).mean()
    volume_dry = vol5 / vol20.replace(0, np.nan)
    signed_vol = np.sign(close.diff()).fillna(0) * volume
    obv = signed_vol.cumsum()
    obv_slope = obv.diff(5) / obv.rolling(20).std().replace(0, np.nan)
    up_vol = volume.where(close > prev, 0).rolling(10).sum()
    down_vol = volume.where(close < prev, 0).rolling(10).sum()
    up_down_ratio = up_vol / down_vol.replace(0, np.nan)
    avg_dollar_vol = (close * volume).rolling(20).mean()

    # Relative strength is calculated from price returns aligned to SPY dates.
    b = benchmark.rename("SPY") if isinstance(benchmark, pd.Series) else pd.Series(dtype=float)
    aligned = pd.concat([close.rename("stock"), b], axis=1).dropna()
    rs20 = pd.Series(index=d.index, dtype=float)
    rs60 = pd.Series(index=d.index, dtype=float)
    if len(aligned) >= 61:
        s20 = aligned.stock.pct_change(20) - aligned.SPY.pct_change(20)
        s60 = aligned.stock.pct_change(60) - aligned.SPY.pct_change(60)
        rs20.loc[s20.index] = s20
        rs60.loc[s60.index] = s60

    # DMI / ADX (Wilder-style smoothing).
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_w = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_w
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False).mean()

    f = pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume,
        "ATR": atr, "ATR_pct": atr_pct, "EMA9": ema9, "EMA20": ema20, "EMA21": ema21,
        "SMA50": sma50, "SMA200": sma200, "RSI": rsi, "MACD_hist": macd_hist,
        "BB_width": bb_width, "BB_percentile": bb_percentile, "ATR_ratio": atr_ratio,
        "Prior_high20": prior_high20, "Prior_high55": prior_high55,
        "Dist_resistance": dist_resistance, "Higher_lows": higher_lows,
        "Vol20": vol20, "Vol5": vol5, "Volume_dry": volume_dry,
        "OBV_slope": obv_slope, "Up_down_vol": up_down_ratio,
        "Avg_dollar_vol": avg_dollar_vol, "RS20": rs20, "RS60": rs60,
        "ADX": adx, "Plus_DI": plus_di, "Minus_DI": minus_di,
    })
    return f

def score_features(f):
    """Create a 0-100 pre-breakout score from information available at each close."""
    x = f.copy()
    # 25: contraction (BB width percentile + ATR contraction)
    bb_pts = np.select([x.BB_percentile <= .15, x.BB_percentile <= .25, x.BB_percentile <= .40], [20, 15, 8], default=0)
    atr_pts = np.select([x.ATR_ratio <= .80, x.ATR_ratio <= .90, x.ATR_ratio <= 1.0], [5, 3, 1], default=0)
    x["Contraction_pts"] = bb_pts + atr_pts
    # 20: leadership versus benchmark
    rs20_pts = np.select([x.RS20 >= .05, x.RS20 > .02, x.RS20 > 0], [10, 8, 5], default=0)
    rs60_pts = np.select([x.RS60 >= .10, x.RS60 > .04, x.RS60 > 0], [10, 8, 5], default=0)
    x["Relative_strength_pts"] = rs20_pts + rs60_pts
    # 15: price close to resistance, with a higher-low structure
    proximity_pts = np.select([
        (x.Dist_resistance >= 0) & (x.Dist_resistance <= .015),
        (x.Dist_resistance > .015) & (x.Dist_resistance <= .03),
        (x.Dist_resistance > .03) & (x.Dist_resistance <= .05),
        x.Close > x.Prior_high20,
    ], [10, 8, 4, 5], default=0)
    x["Structure_pts"] = proximity_pts + np.where(x.Higher_lows.fillna(False), 5, 0)
    # 15: volume dries up in base, while up-day volume / OBV support accumulation
    dry_pts = np.select([x.Volume_dry <= .70, x.Volume_dry <= .85, x.Volume_dry <= 1.0], [5, 4, 2], default=0)
    ud_pts = np.select([x.Up_down_vol >= 1.5, x.Up_down_vol >= 1.15, x.Up_down_vol > 1], [5, 4, 2], default=0)
    obv_pts = np.where(x.OBV_slope > 0, 5, 0)
    x["Volume_pts"] = dry_pts + ud_pts + obv_pts
    # 10: trend alignment
    trend_pts = (
        np.where(x.Close > x.SMA50, 4, 0)
        + np.where(x.SMA50 > x.SMA50.shift(10), 3, 0)
        + np.where(x.EMA20 > x.EMA21, 3, 0)
    )
    x["Trend_pts"] = trend_pts
    # 10: momentum should be constructive but not exhausted
    momentum_pts = (
        np.select([x.RSI.between(52, 67), x.RSI.between(48, 72)], [5, 3], default=0)
        + np.where(x.MACD_hist > x.MACD_hist.shift(3), 3, 0)
        + np.where((x.ADX >= 15) & (x.Plus_DI > x.Minus_DI), 2, 0)
    )
    x["Momentum_pts"] = momentum_pts
    x["Liquidity_pts"] = np.where(x.Avg_dollar_vol >= 20_000_000, 5, np.where(x.Avg_dollar_vol >= 5_000_000, 3, 0))
    parts = ["Contraction_pts", "Relative_strength_pts", "Structure_pts", "Volume_pts", "Trend_pts", "Momentum_pts", "Liquidity_pts"]
    x["Score"] = x[parts].sum(axis=1).clip(0, 100)
    x["Breakout_confirmed"] = (
        (x.Close > x.Prior_high20)
        & (x.Volume >= 1.5 * x.Vol20)
        & (((x.Close-x.Low) / (x.High-x.Low).replace(0, np.nan)) >= .70)
    )
    x["Prebreakout"] = (x.Score >= 75) & (x.Close <= x.Prior_high20) & (x.Dist_resistance.between(0, .05))
    return x

def analyze_symbol(symbol, hist, benchmark):
    f = score_features(build_features(hist, benchmark))
    if f.empty:
        return None
    r = f.iloc[-1]
    required = ["Score", "ATR", "RSI", "Prior_high20", "Dist_resistance", "Avg_dollar_vol", "RS20", "RS60"]
    if any(pd.isna(r[k]) for k in required) or not np.isfinite(float(r.Score)):
        return None
    if r.Close < 5 or r.Avg_dollar_vol < 5_000_000:
        return None
    confirmed = bool(r.Breakout_confirmed)
    pre = bool(r.Prebreakout)
    status = "BREAKOUT CONFIRMED" if confirmed else ("PRE-BREAKOUT WATCH" if pre else "DEVELOPING" if r.Score >= 60 else "LOW PRIORITY")
    entry_ceiling = float(r.Close + r.ATR)
    stop = float(r.Close - 2*r.ATR)
    return {
        "Ticker": symbol, "As of": pd.Timestamp(f.index[-1]).date().isoformat(),
        "Status": status, "Score /100": int(r.Score), "Close ($)": round(float(r.Close), 2),
        "Resistance ($)": round(float(r.Prior_high20), 2),
        "Distance to resistance (%)": round(float(r.Dist_resistance)*100, 2),
        "BB width percentile": round(float(r.BB_percentile)*100, 1),
        "ATR contraction": round(float(r.ATR_ratio), 2),
        "RS vs SPY 20d (%)": round(float(r.RS20)*100, 2),
        "RS vs SPY 60d (%)": round(float(r.RS60)*100, 2),
        "Volume dry-up ratio": round(float(r.Volume_dry), 2),
        "RSI": round(float(r.RSI), 1), "ADX": round(float(r.ADX), 1),
        "Avg $ volume ($M)": round(float(r.Avg_dollar_vol)/1e6, 1),
        "ATR ($)": round(float(r.ATR), 2), "Next-day max entry ($)": round(entry_ceiling, 2),
        "Indicative stop ($)": round(stop, 2),
        "Contraction": int(r.Contraction_pts), "Relative strength": int(r.Relative_strength_pts),
        "Price structure": int(r.Structure_pts), "Volume": int(r.Volume_pts),
        "Trend": int(r.Trend_pts), "Momentum": int(r.Momentum_pts), "Liquidity": int(r.Liquidity_pts),
        "_score": float(r.Score),
    }

# ----------------------------- Backtest -----------------------------
def run_backtest(symbol, hist, benchmark, threshold=75, hold_days=20, stop_atr=2.0, target_r=2.0, cost_bps=10):
    f = score_features(build_features(hist, benchmark))
    trades = []
    i = 0
    while i < len(f)-1:
        row = f.iloc[i]
        if pd.isna(row.Score) or row.Score < threshold or row.Close > row.Prior_high20 or not (0 <= row.Dist_resistance <= .05):
            i += 1
            continue
        entry_i = i + 1
        entry = float(f.iloc[entry_i].Open)
        signal_close, atr = float(row.Close), float(row.ATR)
        if not np.isfinite(entry) or entry <= 0 or entry > signal_close + atr:
            i += 1
            continue
        stop = entry - stop_atr*atr
        risk = entry-stop
        if risk <= 0:
            i += 1
            continue
        target = entry + target_r*risk
        last_i = min(len(f)-1, entry_i + hold_days - 1)
        exit_price, exit_i, reason = float(f.iloc[last_i].Close), last_i, "Time exit"
        for j in range(entry_i, last_i+1):
            day = f.iloc[j]
            # Conservative gap handling: if it opens below stop, assume open fill.
            if float(day.Open) <= stop:
                exit_price, exit_i, reason = float(day.Open), j, "Gap below stop"
                break
            hit_stop = float(day.Low) <= stop
            hit_target = float(day.High) >= target
            if hit_stop and hit_target:
                exit_price, exit_i, reason = stop, j, "Stop and target same day (stop assumed first)"
                break
            if hit_stop:
                exit_price, exit_i, reason = stop, j, "Stop"
                break
            if hit_target:
                exit_price, exit_i, reason = target, j, "Target"
                break
        gross_return = exit_price/entry - 1
        net_return = gross_return - 2*(cost_bps/10000)
        r_multiple = ((exit_price-entry)/risk) - (2*cost_bps/10000)*(entry/risk)
        trades.append({
            "Ticker": symbol, "Signal date": pd.Timestamp(f.index[i]).date().isoformat(),
            "Entry date": pd.Timestamp(f.index[entry_i]).date().isoformat(),
            "Exit date": pd.Timestamp(f.index[exit_i]).date().isoformat(),
            "Score": round(float(row.Score), 1), "Entry": round(entry, 2),
            "Exit": round(exit_price, 2), "Exit reason": reason,
            "Return %": round(net_return*100, 2), "R multiple": round(r_multiple, 2),
            "Days held": int(exit_i-entry_i+1),
        })
        i = exit_i + 1  # one open trade per ticker at a time
    return trades

def performance_summary(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, {}
    wins = t[t["R multiple"] > 0]
    losses = t[t["R multiple"] <= 0]
    gross_win = wins["R multiple"].sum()
    gross_loss = abs(losses["R multiple"].sum())
    t = t.sort_values("Exit date").reset_index(drop=True)
    # Trade-by-trade R equity curve; drawdown is measured on cumulative R, not account dollars.
    equity = t["R multiple"].cumsum()
    peak = equity.cummax()
    max_dd = float((equity-peak).min()) if len(equity) else 0.0
    stats = {
        "Trades": len(t), "Win rate": len(wins)/len(t)*100,
        "Avg return": t["Return %"].mean(), "Median return": t["Return %"].median(),
        "Profit factor": gross_win/gross_loss if gross_loss > 0 else float("inf"),
        "Average R": t["R multiple"].mean(), "Max drawdown (R)": max_dd,
        "Avg holding days": t["Days held"].mean(),
    }
    return t, stats

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.header("Scanner settings")
    universe = st.radio("Stock universe", ["S&P 500 + Nasdaq-100", "Custom tickers"], index=0)
    custom = st.text_area("Tickers (comma-separated)", "NVDA, AMD, PLTR, META, AMZN, MSFT, AVGO, MU, TSLA, COIN") if universe == "Custom tickers" else ""
    min_score = st.slider("Minimum watchlist score", 60, 95, 75, 5)
    st.caption("Data: Yahoo Finance via yfinance. Quotes may be delayed, incomplete or rate-limited.")
    st.divider()
    st.header("Risk planning")
    account = st.number_input("Account equity ($)", min_value=100.0, value=5000.0, step=250.0)
    risk_pct = st.slider("Risk budget per idea (%)", 0.25, 2.0, 0.5, 0.25)
    max_position_pct = st.slider("Maximum position size (%)", 5, 50, 20, 5)

# ----------------------------- Main UI -----------------------------
tab_scan, tab_backtest, tab_rules = st.tabs(["🔎 Pre-breakout scanner", "🧪 Historical backtest", "📘 Strategy & risk rules"])

with tab_scan:
    st.markdown("Find tightening bases and relative-strength leaders approaching resistance. A watchlist alert is **not** a buy signal.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Watchlist threshold", f"{min_score}/100")
    c2.metric("Risk budget / idea", f"${account*risk_pct/100:,.2f}")
    c3.metric("Max position value", f"${account*max_position_pct/100:,.2f}")
    if st.button("Run pre-breakout scan", type="primary", use_container_width=True):
        try:
            with st.spinner("Preparing stock universe and market data..."):
                symbols = ([x.strip().upper().replace(".", "-") for x in custom.replace("\n", ",").split(",") if x.strip()]
                           if universe == "Custom tickers" else load_universe())
                symbols = list(dict.fromkeys(symbols))
                benchmark = download_benchmark("3y")
                data = download_prices(symbols, "3y")
            if not data:
                st.error("No usable price histories were returned. Try custom tickers or retry later.")
            else:
                rows, errors = [], 0
                prog = st.progress(0, text="Calculating setup scores...")
                for n, (sym, hist) in enumerate(data.items(), 1):
                    try:
                        item = analyze_symbol(sym, hist, benchmark)
                        if item:
                            rows.append(item)
                    except Exception:
                        errors += 1
                    if n % 10 == 0 or n == len(data):
                        prog.progress(n/len(data), text=f"Analyzed {n}/{len(data)} symbols")
                result = pd.DataFrame(rows)
                if not result.empty:
                    result = result.sort_values(["_score", "Distance to resistance (%)"], ascending=[False, True]).reset_index(drop=True)
                st.session_state["scan_results"] = result
                st.session_state["scan_data_count"] = len(data)
                st.session_state["scan_errors"] = errors
        except Exception as exc:
            st.error(f"Scan failed: {exc}")

    if "scan_results" in st.session_state:
        result = st.session_state["scan_results"]
        st.caption(f"Analyzed {st.session_state.get('scan_data_count', 0)} symbols · Calculation errors: {st.session_state.get('scan_errors', 0)}")
        if result.empty:
            st.warning("No symbols had enough valid data to score.")
        else:
            watch = result[(result["Score /100"] >= min_score) & result["Status"].isin(["PRE-BREAKOUT WATCH", "BREAKOUT CONFIRMED"])].copy()
            a, b, c = st.columns(3)
            a.metric("Pre-breakout watches", int((watch.Status == "PRE-BREAKOUT WATCH").sum()))
            b.metric("Confirmed breakouts", int((watch.Status == "BREAKOUT CONFIRMED").sum()))
            c.metric("Highest score", int(result["Score /100"].max()))
            st.subheader("Highest-ranked setups")
            display = watch.drop(columns=["_score"], errors="ignore")
            if display.empty:
                st.info("No stocks currently meet the selected score and setup conditions. Lower the threshold to inspect developing candidates.")
            else:
                st.dataframe(display, use_container_width=True, hide_index=True)
                st.download_button("Download watchlist CSV", display.to_csv(index=False).encode("utf-8"), "breakout_scout_watchlist.csv", "text/csv")
            with st.expander("Show all scored stocks"):
                st.dataframe(result.drop(columns=["_score"], errors="ignore"), use_container_width=True, hide_index=True)
                st.download_button("Download all scores CSV", result.drop(columns=["_score"], errors="ignore").to_csv(index=False).encode("utf-8"), "breakout_scout_all_scores.csv", "text/csv")
            st.caption("Scores rank setup quality; they are not probabilities of a successful breakout. Resistance is based on the prior 20 completed sessions.")

with tab_backtest:
    st.markdown("Test the same pre-breakout conditions on historical daily bars. This is a simplified event study, not a live execution simulation.")
    bt_symbols = st.text_input("Backtest tickers (comma-separated)", "SPY, QQQ, NVDA, AMD, META, AMZN, MSFT, AVGO, MU, PLTR")
    b1, b2, b3, b4 = st.columns(4)
    bt_threshold = b1.slider("Signal score", 60, 95, 75, 5, key="bt_score")
    bt_days = b2.slider("Maximum holding days", 2, 20, 20, 1)
    bt_stop = b3.slider("Initial stop (ATR)", 1.0, 4.0, 2.0, 0.25)
    bt_target = b4.slider("Profit target (R)", 1.0, 4.0, 2.0, 0.25)
    cost_bps = st.number_input("Estimated cost per side (basis points)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    if st.button("Run historical backtest", type="primary"):
        symbols = list(dict.fromkeys(x.strip().upper().replace(".", "-") for x in bt_symbols.split(",") if x.strip()))
        with st.spinner("Downloading history and simulating historical signals..."):
            bench = download_benchmark("5y")
            prices = download_prices(symbols, "5y")
            all_trades = []
            for sym, hist in prices.items():
                try:
                    all_trades.extend(run_backtest(sym, hist, bench, bt_threshold, bt_days, bt_stop, bt_target, cost_bps))
                except Exception:
                    continue
            trades, stats = performance_summary(all_trades)
            st.session_state["bt_trades"] = trades
            st.session_state["bt_stats"] = stats
            st.session_state["bt_requested"] = len(symbols)
            st.session_state["bt_downloaded"] = len(prices)
    if "bt_stats" in st.session_state:
        stats = st.session_state["bt_stats"]
        st.caption(f"Requested {st.session_state.get('bt_requested', 0)} symbols · Usable histories {st.session_state.get('bt_downloaded', 0)}")
        if not stats:
            st.warning("No historical trades met the rules. Try a lower threshold or more tickers.")
        else:
            m = st.columns(4)
            m[0].metric("Trades", f"{stats['Trades']}")
            m[1].metric("Win rate", f"{stats['Win rate']:.1f}%")
            m[2].metric("Profit factor", "∞" if math.isinf(stats["Profit factor"]) else f"{stats['Profit factor']:.2f}")
            m[3].metric("Average trade", f"{stats['Avg return']:.2f}%")
            m2 = st.columns(4)
            m2[0].metric("Average R", f"{stats['Average R']:.2f}R")
            m2[1].metric("Median return", f"{stats['Median return']:.2f}%")
            m2[2].metric("Max drawdown", f"{stats['Max drawdown (R)']:.2f}R")
            m2[3].metric("Avg days held", f"{stats['Avg holding days']:.1f}")
            trades = st.session_state["bt_trades"]
            st.dataframe(trades, use_container_width=True, hide_index=True)
            st.download_button("Download backtest trades CSV", trades.to_csv(index=False).encode("utf-8"), "breakout_scout_backtest.csv", "text/csv")
            st.warning("Backtest limitations: Yahoo Finance history is not a point-in-time survivorship-free database; corporate actions/data revisions may affect results; fills use daily OHLC assumptions; if stop and target are both touched on one day, the stop is assumed first. Results are not a forecast.")

with tab_rules:
    st.subheader("100-point pre-breakout score")
    rules = pd.DataFrame([
        ("Volatility contraction", "25", "Bollinger Band Width percentile over 120 sessions (20 pts) + ATR% contraction (5 pts)"),
        ("Relative strength vs SPY", "20", "20-day relative return (10 pts) + 60-day relative return (10 pts)"),
        ("Price structure", "15", "Within 5% of prior 20-day high (up to 10 pts) + higher lows (5 pts)"),
        ("Volume / accumulation", "15", "Volume drying up in base (5) + up/down volume (5) + positive OBV slope (5)"),
        ("Trend alignment", "10", "Above rising SMA50 + EMA20 above EMA21"),
        ("Momentum", "10", "Constructive RSI + improving MACD histogram + positive DMI"),
        ("Liquidity", "5", "Average daily dollar volume: full points at $20M or more"),
    ], columns=["Component", "Weight", "Calculation"])
    st.dataframe(rules, use_container_width=True, hide_index=True)
    st.subheader("Signal definitions")
    st.markdown("""
- **PRE-BREAKOUT WATCH:** score meets the threshold, price is at or below the prior 20-session high, and is within 5% of that resistance.
- **BREAKOUT CONFIRMED:** close is above prior 20-session high, volume is at least 1.5× the prior 20-session average, and close is in the top 30% of the day's range.
- **DEVELOPING:** score is at least 60 but does not yet meet the watch conditions.
- **LOW PRIORITY:** score below 60.

### Illustrative trade plan (not an automatic recommendation)
- Watch the stock while it approaches resistance; do not buy solely because it has a high score.
- Require a daily close above resistance with meaningful relative volume for confirmation.
- Avoid chasing a next-day open more than 1 ATR above the signal close.
- The scanner displays an indicative stop at 2 ATR below the signal close. Recalculate from the actual entry and retain the entry-day ATR.
- Position sizing formula: risk budget ÷ (planned entry − stop), capped by the maximum position value.

### Backtest assumptions
- Signal is calculated after each daily close; entry is next session's open.
- If the next open is more than 1 ATR above the signal close, the trade is skipped.
- Stop = entry − configured ATR multiple; target = configured R multiple.
- Maximum holding period is 2–20 sessions. If stop and target both trade within one daily bar, stop is assumed to occur first.
- Estimated round-trip costs are deducted. No market impact, borrow costs, taxes, or real bid/ask spread model is included.
- One open simulated position per ticker at a time. The displayed drawdown is in cumulative R, not a portfolio equity curve.

### Important limitations
This is a heuristic research tool, not a validated profitable strategy. Yahoo Finance data can be delayed, incomplete, revised, or rate-limited. Historical results may contain survivorship bias and are not point-in-time. Test on a separate unseen period and paper-trade before considering real capital. The app does not connect to a brokerage, inspect holdings, send orders, or guarantee stop execution.
""")

st.divider()
st.caption("Breakout Scout · Educational research software · No investment performance is guaranteed.")
