import os
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="V2 Manual Trade Desk", layout="wide", initial_sidebar_state="collapsed")

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #f0f2f6; }
    .signal-card {
        padding: 14px 18px;
        border-radius: 12px;
        font-weight: 700;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .call-card { background: rgba(0, 200, 117, 0.16); color: #00e68a; border-color: #00c875; }
    .put-card  { background: rgba(255, 75, 75, 0.16);  color: #ff6b6b; border-color: #ff4b4b; }
    .wait-card { background: rgba(255, 193, 7, 0.14);  color: #ffd166; border-color: #f4a261; }
    .alert-banner {
        padding: 12px 16px;
        border-radius: 10px;
        font-weight: 700;
        margin: 8px 0 12px 0;
        border: 1px solid rgba(255,255,255,0.14);
    }
    .call-banner { background: rgba(0, 200, 117, 0.18); color: #00f59b; border-color: #00c875; }
    .put-banner  { background: rgba(255, 75, 75, 0.18);  color: #ff7b7b; border-color: #ff4b4b; }
    .rule-box {
        background: #161b22;
        border-left: 4px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.88rem;
        margin-bottom: 10px;
    }
    div.stButton > button[kind="primary"] {
        background-color: #b91c1c;
        border-color: #ef4444;
        color: white;
        font-weight: 700;
        letter-spacing: 0.4px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- 8 Real (Non-OTC) Forex Pairs ----------
PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CHF": "USDCHF=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
}
PAIR_LIST = list(PAIRS.keys())
MODE_OPTIONS = ["ALL (Scanner)"] + PAIR_LIST

TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15}
LOG_FILE = "v2_trade_logs.csv"
IST = timezone(timedelta(hours=5, minutes=30))
EMPTY_LOGS = pd.DataFrame(columns=[
    "settled_utc", "pair", "tf", "bias", "confidence", "votes",
    "entry_ist", "exit_ist", "entry_price", "exit_price", "result", "source"
])

# ---------- Session State ----------
if "queue" not in st.session_state:
    st.session_state.queue = []
if "confirm_reset" not in st.session_state:
    st.session_state.confirm_reset = False
if "scan_results" not in st.session_state:
    st.session_state.scan_results = None
if "selected_mode" not in st.session_state or st.session_state.selected_mode not in MODE_OPTIONS:
    st.session_state.selected_mode = "GBP/USD"
if "last_alert_key" not in st.session_state:
    st.session_state.last_alert_key = ""
if "active_popup_banner" not in st.session_state:
    st.session_state.active_popup_banner = None
if "logs" not in st.session_state:
    if os.path.exists(LOG_FILE):
        try:
            loaded = pd.read_csv(LOG_FILE)
            st.session_state.logs = loaded if not loaded.empty else EMPTY_LOGS.copy()
        except Exception:
            st.session_state.logs = EMPTY_LOGS.copy()
    else:
        st.session_state.logs = EMPTY_LOGS.copy()

# ---------- Indicators ----------
def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]

    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["SMA20"] = close.rolling(20).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIG"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIG"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    df["STOCH_K"] = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    df["STOCH_D"] = df["STOCH_K"].rolling(3).mean()

    bb_std = close.rolling(20).std()
    df["BB_UP"] = df["SMA20"] + 2 * bb_std
    df["BB_DN"] = df["SMA20"] - 2 * bb_std

    tp = (high + low + close) / 3
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    df["CCI"] = (tp - tp_sma) / (0.015 * tp_mad.replace(0, np.nan))
    df["WILLR"] = -100 * (high14 - close) / (high14 - low14).replace(0, np.nan)

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_s = df["ATR"].replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr_s
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.rolling(14).mean()
    df["PLUS_DI"] = plus_di
    df["MINUS_DI"] = minus_di

    hl2 = (high + low) / 2
    df["ST_UP"] = hl2 - 2.0 * df["ATR"]
    df["ST_DN"] = hl2 + 2.0 * df["ATR"]
    df["DC_HI"] = high.rolling(20).max().shift(1)
    df["DC_LO"] = low.rolling(20).min().shift(1)
    return df

@st.cache_data(ttl=12, show_spinner=False)
def fetch_candles(ticker: str, interval: str) -> pd.DataFrame:
    period = "2d" if interval == "1m" else "5d" if interval == "5m" else "1mo"
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return calc_indicators(df)

# ---------- 15 Strategies Engine ----------
def run_15_strategies(df: pd.DataFrame) -> dict[str, str]:
    if len(df) < 60:
        return {f"Strategy {i}": "HOLD" for i in range(1, 16)}
    c, p = df.iloc[-1], df.iloc[-2]
    body_c, body_p = c["Close"] - c["Open"], p["Close"] - p["Open"]
    return {
        "1. EMA Ribbon (9/21/50)": "CALL" if c["EMA9"] > c["EMA21"] > c["EMA50"] else "PUT" if c["EMA9"] < c["EMA21"] < c["EMA50"] else "HOLD",
        "2. EMA Cross (9/21)": "CALL" if c["EMA9"] > c["EMA21"] else "PUT",
        "3. MACD Signal Cross": "CALL" if c["MACD"] > c["MACD_SIG"] else "PUT" if c["MACD"] < c["MACD_SIG"] else "HOLD",
        "4. MACD Histogram": "CALL" if c["MACD_HIST"] > p["MACD_HIST"] and c["MACD_HIST"] > 0 else "PUT" if c["MACD_HIST"] < p["MACD_HIST"] and c["MACD_HIST"] < 0 else "HOLD",
        "5. RSI Trend Zone": "CALL" if c["RSI"] > 55 else "PUT" if c["RSI"] < 45 else "HOLD",
        "6. RSI Reversal": "CALL" if c["RSI"] < 30 else "PUT" if c["RSI"] > 70 else "HOLD",
        "7. Stochastic Cross": "CALL" if c["STOCH_K"] > c["STOCH_D"] and c["STOCH_K"] < 80 else "PUT" if c["STOCH_K"] < c["STOCH_D"] and c["STOCH_K"] > 20 else "HOLD",
        "8. Bollinger Bounce": "CALL" if c["Close"] <= c["BB_DN"] else "PUT" if c["Close"] >= c["BB_UP"] else "HOLD",
        "9. Bollinger Mid": "CALL" if c["Close"] > c["SMA20"] else "PUT" if c["Close"] < c["SMA20"] else "HOLD",
        "10. CCI (±100)": "CALL" if c["CCI"] > 100 else "PUT" if c["CCI"] < -100 else "HOLD",
        "11. Williams %R": "CALL" if c["WILLR"] < -80 else "PUT" if c["WILLR"] > -20 else "HOLD",
        "12. ADX / DI": "CALL" if c["ADX"] > 20 and c["PLUS_DI"] > c["MINUS_DI"] else "PUT" if c["ADX"] > 20 and c["MINUS_DI"] > c["PLUS_DI"] else "HOLD",
        "13. ATR Band": "CALL" if c["Close"] > c["ST_DN"] else "PUT" if c["Close"] < c["ST_UP"] else "HOLD",
        "14. Donchian Breakout": "CALL" if not np.isnan(c["DC_HI"]) and c["Close"] > c["DC_HI"] else "PUT" if not np.isnan(c["DC_LO"]) and c["Close"] < c["DC_LO"] else "HOLD",
        "15. Candle Action": "CALL" if body_c > 0 and (body_c > abs(body_p) or p["Close"] < p["Open"]) else "PUT" if body_c < 0 and (abs(body_c) > abs(body_p) or p["Close"] > p["Open"]) else "HOLD",
    }

def score_signal_15(df: pd.DataFrame) -> dict:
    votes = run_15_strategies(df)
    call_v = sum(1 for v in votes.values() if v == "CALL")
    put_v = sum(1 for v in votes.values() if v == "PUT")
    if call_v + put_v == 0:
        return {"bias": "WAIT", "score": 50, "confidence": 0, "votes_str": "0/15", "call_v": 0, "put_v": 0, "votes_map": votes}

    bias = "CALL" if call_v >= put_v else "PUT"
    top_v = max(call_v, put_v)
    confidence = int(round((top_v / 15.0) * 100))
    score = int(min(97, max(45, 45 + (top_v / 15.0) * 52)))
    votes_str = f"{top_v}/15"
    return {"bias": bias, "score": score, "confidence": confidence, "votes_str": votes_str, "call_v": call_v, "put_v": put_v, "votes_map": votes}

def evaluate_pair(p_name: str, tf_val: str, min_sc: int, use_mtf_flag: bool) -> dict | None:
    df = fetch_candles(PAIRS[p_name], tf_val)
    if df.empty:
        return None
    sig = score_signal_15(df)
    raw_bias, score, confidence = sig["bias"], sig["score"], sig["confidence"]

    last_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_price
    price_diff = last_price - prev_price
    price_pct = (price_diff / prev_price * 100) if prev_price else 0.0
    last_rsi = float(df["RSI"].iloc[-1])

    mtf_note = "Off"
    mtf_aligned = True
    if use_mtf_flag and tf_val != "15m":
        df_15 = fetch_candles(PAIRS[p_name], "15m")
        if not df_15.empty:
            sig15 = score_signal_15(df_15)
            mtf_note = f"{sig15['bias']} ({sig15['confidence']}%)"
            if sig15["bias"] != raw_bias:
                mtf_aligned = False

    final_bias = raw_bias if (score >= min_sc and mtf_aligned) else "WAIT"
    return {
        "pair": p_name, "df": df, "raw_bias": raw_bias, "final_bias": final_bias,
        "score": score, "confidence": confidence, "votes_str": sig["votes_str"],
        "call_v": sig["call_v"], "put_v": sig["put_v"], "votes_map": sig["votes_map"],
        "price": last_price, "price_diff": price_diff, "price_pct": price_pct,
        "rsi": last_rsi, "mtf_note": mtf_note,
    }

def get_entry_exit_ist(tf_val: str, now_utc: datetime) -> tuple[str, str, datetime]:
    mins = TF_MINUTES.get(tf_val, 5)
    entry_dt = now_utc.astimezone(IST)
    exit_utc = now_utc + timedelta(minutes=mins)
    exit_dt = exit_utc.astimezone(IST)
    return entry_dt.strftime("%I:%M:%S %p"), exit_dt.strftime("%I:%M:%S %p"), exit_utc

def play_sound_beep():
    components.html(
        """
        <script>
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            const ctx = new AudioCtx();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine"; osc.frequency.value = 920; gain.gain.value = 0.09;
            osc.connect(gain); gain.connect(ctx.destination);
            osc.start(); setTimeout(() => { osc.stop(); ctx.close(); }, 240);
        } catch (e) {}
        </script>
        """,
        height=0,
    )

def trigger_signal_popup(
    pair_name: str, bias: str, confidence: int, votes_str: str,
    tf_val: str, price_str: str, entry_ist: str, exit_ist: str, sound_enabled: bool
):
    if bias not in ("CALL", "PUT"):
        return
    alert_key = f"{pair_name}|{bias}|{tf_val}|{votes_str}|{entry_ist}"
    icon = "🟢" if bias == "CALL" else "🔴"
    banner_cls = "call-banner" if bias == "CALL" else "put-banner"
    timing = f"Entry {entry_ist} → Exit {exit_ist} IST"
    st.session_state.active_popup_banner = {
        "cls": banner_cls,
        "text": f"{icon} {pair_name} ({tf_val}) → {bias} | {confidence}% | {votes_str} @ {price_str} | {timing}",
    }
    if st.session_state.last_alert_key != alert_key:
        st.session_state.last_alert_key = alert_key
        st.toast(f"{icon} {pair_name} {bias} ({confidence}%, {votes_str}) | {timing}", icon="🚨")
        if sound_enabled:
            play_sound_beep()

def save_logs():
    st.session_state.logs.to_csv(LOG_FILE, index=False)

def fmt_price(pair: str, val: float) -> str:
    return f"{val:.3f}" if "JPY" in pair else f"{val:.5f}"

def settle_trade(item: dict, exit_price: float, result: str, source: str):
    row = {
        "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair": item["pair"],
        "tf": item["tf"],
        "bias": item["bias"],
        "confidence": f"{item['confidence']}%",
        "votes": item["votes_str"],
        "entry_ist": item.get("entry_ist", ""),
        "exit_ist": item.get("exit_ist", ""),
        "entry_price": item["price"],
        "exit_price": round(exit_price, 3 if "JPY" in item["pair"] else 5),
        "result": result,
        "source": source,
    }
    st.session_state.logs = pd.concat([st.session_state.logs, pd.DataFrame([row])], ignore_index=True)
    save_logs()

# ---------- Header ----------
st.markdown("## V2 Manual Trade Desk")
st.caption("CALL/PUT + Confidence % + X/15 Votes | Entry & Exit IST Time | Auto Win/Loss (Est.) + Chart")

# ---------- Top Controls ----------
c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
with c1:
    mode = st.selectbox("Pair / Mode", MODE_OPTIONS, index=MODE_OPTIONS.index(st.session_state.selected_mode), key="mode_select")
    st.session_state.selected_mode = mode
with c2:
    tf = st.selectbox("Timeframe", ["5m", "15m", "1m"], index=0)
with c3:
    min_score = st.selectbox("Min Score", [72, 78, 84, 90], index=1)
with c4:
    auto_live = st.toggle("Live Auto", value=True)
with c5:
    st.write("")
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.session_state.scan_results = None
        st.rerun()

# ---------- 8 Clickable Live Rate Boxes ----------
box_cols = st.columns(4)
for i, p_name in enumerate(PAIR_LIST):
    p_df = fetch_candles(PAIRS[p_name], tf)
    if not p_df.empty and len(p_df) >= 2:
        cur_p = float(p_df["Close"].iloc[-1])
        prev_p = float(p_df["Close"].iloc[-2])
        chg_pct = ((cur_p - prev_p) / prev_p) * 100 if prev_p else 0.0
        arrow = "▲" if chg_pct >= 0 else "▼"
        mark = "● " if p_name == mode else ""
        label = f"{mark}{p_name}  {fmt_price(p_name, cur_p)}  {arrow}{chg_pct:+.2f}%"
    else:
        label = f"{'● ' if p_name == mode else ''}{p_name}  --"
    with box_cols[i % 4]:
        if st.button(label, key=f"box_{p_name}", use_container_width=True):
            st.session_state.selected_mode = p_name
            st.rerun()

# ---------- Toggles & Guard ----------
g1, g2, g3, g4 = st.columns([1.2, 0.9, 1.2, 1.8])
with g1:
    use_mtf = st.checkbox("15m Trend Filter", value=True)
with g2:
    sound_alert = st.checkbox("Sound Beep", value=True)
with g3:
    auto_settle = st.checkbox("Auto Win/Loss (Est.)", value=True)
with g4:
    st.markdown('<div class="rule-box">📌 Auto-settle spot estimate hai; exact broker result ke liye WIN/LOSS dabao.</div>', unsafe_allow_html=True)

# Top Alert Banner
if st.session_state.active_popup_banner:
    b_info = st.session_state.active_popup_banner
    pb1, pb2 = st.columns([6, 1])
    with pb1:
        st.markdown(f'<div class="alert-banner {b_info["cls"]}">{b_info["text"]}</div>', unsafe_allow_html=True)
    with pb2:
        st.write("")
        if st.button("Clear", use_container_width=True):
            st.session_state.active_popup_banner = None
            st.rerun()

logs_df = st.session_state.logs
if len(logs_df) >= 2 and list(logs_df["result"].tail(2)) == ["LOSS", "LOSS"]:
    st.error("🛑 **2 Consecutive LOSS!** Session pause karke CSV backup download karo.")

now_utc = datetime.now(timezone.utc)
entry_ist, exit_ist, exit_utc = get_entry_exit_ist(tf, now_utc)

# ---------- Auto Win/Loss Settlement ----------
if auto_settle and st.session_state.queue:
    remaining, settled_any = [], False
    for item in st.session_state.queue:
        exit_dt = datetime.fromisoformat(item["exit_utc"])
        if now_utc >= exit_dt:
            q_df = fetch_candles(PAIRS[item["pair"]], item["tf"])
            if not q_df.empty:
                cur_px = float(q_df["Close"].iloc[-1])
                entry_px = float(item["price"])
                res = "WIN" if (cur_px > entry_px if item["bias"] == "CALL" else cur_px < entry_px) else "LOSS"
                settle_trade(item, cur_px, res, "AUTO_EST")
                settled_any = True
                continue
        remaining.append(item)
    if settled_any:
        st.session_state.queue = remaining
        st.rerun()

# ---------- Scanner Helper ----------
def run_all_scan():
    rows, best_valid = [], None
    for p_name in PAIR_LIST:
        ev = evaluate_pair(p_name, tf, min_score, use_mtf)
        if not ev:
            continue
        rows.append({
            "Pair": p_name,
            "Price": fmt_price(p_name, ev["price"]),
            "Change %": f"{ev['price_pct']:+.2f}%",
            "Signal": ev["final_bias"],
            "Confidence": f"{ev['confidence']}%",
            "Votes": ev["votes_str"],
            "Entry": entry_ist,
            "Exit": exit_ist,
            "15m": ev["mtf_note"],
        })
        if ev["final_bias"] in ("CALL", "PUT") and (best_valid is None or ev["confidence"] > best_valid["confidence"]):
            best_valid = ev
    if rows:
        df_scan = pd.DataFrame(rows)
        rank = {"CALL": 0, "PUT": 1, "WAIT": 2}
        df_scan["_r"] = df_scan["Signal"].map(rank).fillna(3)
        st.session_state.scan_results = df_scan.sort_values(by=["_r", "Confidence"], ascending=[True, False]).drop(columns=["_r"])
    if best_valid:
        trigger_signal_popup(
            best_valid["pair"], best_valid["final_bias"], best_valid["confidence"],
            best_valid["votes_str"], tf, fmt_price(best_valid["pair"], best_valid["price"]),
            entry_ist, exit_ist, sound_alert
        )

# ---------- ALL vs Manual ----------
if mode == "ALL (Scanner)":
    st.markdown("### All 8 Pairs Scanner")
    sc1, sc2 = st.columns([2, 1])
    with sc1:
        if st.button("Scan All 8 Pairs Now", type="primary", use_container_width=True):
            run_all_scan()
    with sc2:
        if st.button("Open Best Signal in Manual", use_container_width=True):
            run_all_scan()
            sr = st.session_state.scan_results
            if sr is not None and not sr.empty:
                valid = sr[sr["Signal"].isin(["CALL", "PUT"])]
                best_pair = valid.iloc[0]["Pair"] if not valid.empty else sr.iloc[0]["Pair"]
                st.session_state.selected_mode = best_pair
                st.rerun()
    if st.session_state.scan_results is None:
        run_all_scan()
    if st.session_state.scan_results is not None and not st.session_state.scan_results.empty:
        st.dataframe(st.session_state.scan_results, use_container_width=True, hide_index=True)
else:
    ev = evaluate_pair(mode, tf, min_score, use_mtf)
    if not ev:
        st.error("Feed load nahi hua. Thodi der baad Refresh dabao.")
        st.stop()

    final_bias, confidence, votes_str = ev["final_bias"], ev["confidence"], ev["votes_str"]
    last_price, price_diff, price_pct = ev["price"], ev["price_diff"], ev["price_pct"]
    trigger_signal_popup(
        mode, final_bias, confidence, votes_str, tf,
        fmt_price(mode, last_price), entry_ist, exit_ist, sound_alert
    )

    k1, k2, k3, k4 = st.columns(4)
    card_cls = "call-card" if final_bias == "CALL" else "put-card" if final_bias == "PUT" else "wait-card"
    with k1:
        st.markdown(
            f'<div class="signal-card {card_cls}">{final_bias} • {confidence}% • {votes_str}<br>'
            f'<span style="font-size:0.75rem;font-weight:500;">Entry {entry_ist} → Exit {exit_ist}</span></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.metric("Entry / Exit (IST)", f"{entry_ist} → {exit_ist}")
    with k3:
        st.metric("Price", fmt_price(mode, last_price), delta=f"{price_diff:+.5f} ({price_pct:+.2f}%)" if "JPY" not in mode else f"{price_diff:+.3f} ({price_pct:+.2f}%)")
    with k4:
        st.metric("15m Trend", ev["mtf_note"])

    with st.expander("15 Strategies Breakdown", expanded=False):
        v_rows = [{"Strategy": k, "Vote": v} for k, v in ev["votes_map"].items()]
        st.dataframe(pd.DataFrame(v_rows), use_container_width=True, hide_index=True)

    if st.button("GENERATE TRADE", type="primary", use_container_width=True):
        if final_bias == "WAIT":
            st.warning(f"Signal `WAIT` ({confidence}%, {votes_str}) — entry skip karo.")
        else:
            st.session_state.queue.append({
                "time_utc": now_utc.isoformat(),
                "exit_utc": exit_utc.isoformat(),
                "entry_ist": entry_ist,
                "exit_ist": exit_ist,
                "pair": mode, "tf": tf, "bias": final_bias,
                "confidence": confidence, "votes_str": votes_str,
                "price": round(last_price, 3 if "JPY" in mode else 5),
            })
            st.success(f"Queued: **{mode}** | **{final_bias}** | `{confidence}%` | `{votes_str}` | `{entry_ist} → {exit_ist} IST`")

    plot_df = ev["df"].tail(80)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=plot_df.index, open=plot_df["Open"], high=plot_df["High"], low=plot_df["Low"], close=plot_df["Close"],
        name=mode, increasing_line_color="#00e68a", decreasing_line_color="#ff5c5c",
    ))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA9"], mode="lines", name="EMA 9", line=dict(color="#38bdf8", width=1.4)))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA21"], mode="lines", name="EMA 21", line=dict(color="#f59e0b", width=1.4)))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#c084fc", width=1.6)))

    last_x = plot_df.index[-1]
    for item in st.session_state.queue:
        if item["pair"] == mode:
            entry_px = float(item["price"])
            color = "#00e68a" if item["bias"] == "CALL" else "#ff5c5c"
            fig.add_hline(y=entry_px, line_dash="dash", line_color=color, opacity=0.85)
            fig.add_trace(go.Scatter(
                x=[last_x], y=[entry_px], mode="markers+text",
                marker=dict(size=11, color=color, symbol="diamond"),
                text=[f"{item['bias']} @ {fmt_price(mode, entry_px)} | {item['entry_ist']} → {item['exit_ist']}"],
                textposition="top left",
                name=f"Entry {item['entry_ist']}",
            ))

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        height=420, margin=dict(l=10, r=10, t=25, b=10), xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------- Active Queue ----------
if st.session_state.queue:
    st.markdown("### Active Trade Queue")
    for idx, item in enumerate(list(st.session_state.queue)):
        qc1, qc2, qc3, qc4 = st.columns([4.0, 1, 1, 1])
        qc1.write(
            f"**{item['pair']}** | **{item['bias']}** | `{item['confidence']}%` | `{item['votes_str']}` "
            f"@ `{item['price']}` | `{item.get('entry_ist','')} → {item.get('exit_ist','')}`"
        )
        if qc2.button("WIN", key=f"win_{idx}", use_container_width=True):
            settle_trade(item, item["price"], "WIN", "MANUAL")
            st.session_state.queue.pop(idx)
            st.rerun()
        if qc3.button("LOSS", key=f"loss_{idx}", use_container_width=True):
            settle_trade(item, item["price"], "LOSS", "MANUAL")
            st.session_state.queue.pop(idx)
            st.rerun()
        if qc4.button("DROP", key=f"drop_{idx}", use_container_width=True):
            st.session_state.queue.pop(idx)
            st.rerun()

# ---------- Trade Logs & Fresh Reset ----------
st.markdown("### Trade Logs & Backup")
logs_df = st.session_state.logs
wins = int((logs_df["result"] == "WIN").sum()) if not logs_df.empty else 0
losses = int((logs_df["result"] == "LOSS").sum()) if not logs_df.empty else 0
total = wins + losses
win_rate = (wins / total * 100) if total > 0 else 0.0

m1, m2, m3 = st.columns(3)
m1.metric("Wins", wins)
m2.metric("Losses", losses)
m3.metric("Win Rate", f"{win_rate:.1f}%")

if not logs_df.empty:
    st.dataframe(logs_df.tail(25), use_container_width=True)

b1, b2 = st.columns([1.5, 1])
with b1:
    st.download_button("Download Daily CSV", data=logs_df.to_csv(index=False).encode("utf-8"), file_name="v2_trade_logs.csv", mime="text/csv")
with b2:
    if not st.session_state.confirm_reset:
        if st.button("Delete All Win/Loss (Fresh Start)", use_container_width=True):
            st.session_state.confirm_reset = True
            st.rerun()
    else:
        r1, r2 = st.columns(2)
        if r1.button("Confirm Delete", type="primary", use_container_width=True):
            st.session_state.logs = EMPTY_LOGS.copy()
            st.session_state.queue = []
            if os.path.exists(LOG_FILE):
                os.remove(LOG_FILE)
            st.session_state.confirm_reset = False
            st.rerun()
        if r2.button("Cancel", use_container_width=True):
            st.session_state.confirm_reset = False
            st.rerun()

# ---------- Live Auto-Refresh Loop ----------
if auto_live and not st.session_state.queue:
    time.sleep(20)
    st.cache_data.clear()
    st.rerun()
