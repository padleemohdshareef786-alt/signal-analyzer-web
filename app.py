import os
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="V2 Manual Trade Desk", layout="wide", initial_sidebar_state="collapsed")

# ---------- Styling (Same Layout, Better Colors) ----------
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #f0f2f6; }
    .signal-card {
        padding: 14px 18px;
        border-radius: 10px;
        font-weight: 700;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .call-card { background: rgba(0, 200, 117, 0.14); color: #00e68a; border-color: #00c875; }
    .put-card  { background: rgba(255, 75, 75, 0.14);  color: #ff6b6b; border-color: #ff4b4b; }
    .wait-card { background: rgba(255, 193, 7, 0.12);  color: #ffd166; border-color: #f4a261; }
    .rule-box {
        background: #161b22;
        border-left: 4px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }
    div.stButton > button[kind="primary"] {
        background-color: #b91c1c;
        border-color: #ef4444;
        color: white;
        font-weight: 700;
        letter-spacing: 0.5px;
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

LOG_FILE = "v2_trade_logs.csv"
IST = timezone(timedelta(hours=5, minutes=30))

# ---------- Session State ----------
if "queue" not in st.session_state:
    st.session_state.queue = []
if "logs" not in st.session_state:
    if os.path.exists(LOG_FILE):
        st.session_state.logs = pd.read_csv(LOG_FILE)
    else:
        st.session_state.logs = pd.DataFrame(
            columns=["settled_utc", "pair", "tf", "bias", "score", "price", "result"]
        )

# ---------- Indicators & Strategy Logic ----------
def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = macd - signal

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - close.shift()).abs()
    low_close = (df["Low"] - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    return df

@st.cache_data(ttl=25, show_spinner=False)
def fetch_candles(ticker: str, interval: str) -> pd.DataFrame:
    period = "2d" if interval == "1m" else "5d" if interval == "5m" else "1mo"
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return calc_indicators(df)

def score_signal(df: pd.DataFrame) -> tuple[str, int, list[str]]:
    if len(df) < 55:
        return "WAIT", 50, ["Insufficient candles"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    notes = []

    bull = 50
    bear = 50

    # 1. EMA Trend Alignment
    if last["EMA9"] > last["EMA21"] > last["EMA50"]:
        bull += 18
        notes.append("EMA 9>21>50 Bullish")
    elif last["EMA9"] < last["EMA21"] < last["EMA50"]:
        bear += 18
        notes.append("EMA 9<21<50 Bearish")

    # 2. MACD Momentum
    if last["MACD_HIST"] > 0 and last["MACD_HIST"] > prev["MACD_HIST"]:
        bull += 14
        notes.append("MACD Expanding Up")
    elif last["MACD_HIST"] < 0 and last["MACD_HIST"] < prev["MACD_HIST"]:
        bear += 14
        notes.append("MACD Expanding Down")

    # 3. RSI Zone (Avoid overbought/oversold traps)
    rsi = float(last["RSI"])
    if 52 <= rsi <= 68:
        bull += 12
    elif 32 <= rsi <= 48:
        bear += 12
    elif rsi > 72:
        bear += 6
        notes.append("RSI Overbought")
    elif rsi < 28:
        bull += 6
        notes.append("RSI Oversold")

    # 4. Candle Confirmation + Volatility Filter
    body = abs(last["Close"] - last["Open"])
    atr = float(last["ATR"]) if not np.isnan(last["ATR"]) else 0.0
    if atr > 0 and body < atr * 0.20:
        bull -= 10
        bear -= 10
        notes.append("Low Momentum / Doji")
    elif last["Close"] > last["Open"]:
        bull += 6
    else:
        bear += 6

    if bull >= bear:
        return "CALL", int(min(96, max(40, bull))), notes
    return "PUT", int(min(96, max(40, bear))), notes

def save_logs():
    st.session_state.logs.to_csv(LOG_FILE, index=False)

# ---------- Header (Same V2 Layout) ----------
st.markdown("## V2 Manual Trade Desk")
st.caption("8 Real Non-OTC Pairs | MTF Trend Filter | Auto-Queue on valid CALL/PUT | Daily CSV Backup")

# ---------- Top Controls ----------
c1, c2, c3, c4 = st.columns([2, 1.2, 1.2, 1.2])
with c1:
    pair = st.selectbox("Pair (Non-OTC)", list(PAIRS.keys()), index=0)
with c2:
    tf = st.selectbox("Timeframe", ["5m", "15m", "1m"], index=0)
with c3:
    min_score = st.selectbox("Min Score", [72, 78, 84, 90], index=2)
with c4:
    st.write("")
    if st.button("Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ---------- Strategy Guards ----------
g1, g2 = st.columns([1.2, 2.8])
with g1:
    use_mtf = st.checkbox("15m Trend Filter (Recommended)", value=True)
with g2:
    st.markdown(
        '<div class="rule-box">📌 <b>Rules:</b> Non-OTC pair hi lo • 1 slot = 1 trade • '
        '2 consecutive LOSS par stop • Max 4–6 trades/session.</div>',
        unsafe_allow_html=True,
    )

if tf == "1m":
    st.warning("⚠️ `1m` active hai — wick/spread spikes zyada hote hain. `5m` ya `15m` safer hai.")

# Consecutive Loss Guard
logs_df = st.session_state.logs
if len(logs_df) >= 2 and list(logs_df["result"].tail(2)) == ["LOSS", "LOSS"]:
    st.error("🛑 **2 Consecutive LOSS!** Rule ke hisab se abhi session pause karke CSV backup download karo.")

# ---------- Fetch Data & Evaluate ----------
ticker = PAIRS[pair]
df = fetch_candles(ticker, tf)

if df.empty:
    st.error("Feed load nahi hua. Thodi der baad Refresh dabao.")
    st.stop()

raw_bias, score, notes = score_signal(df)
last_price = float(df["Close"].iloc[-1])
last_rsi = float(df["RSI"].iloc[-1])

# Higher-TF 15m Alignment Filter
mtf_note = "Off"
mtf_aligned = True
if use_mtf and tf != "15m":
    df_15 = fetch_candles(ticker, "15m")
    if not df_15.empty:
        bias_15, score_15, _ = score_signal(df_15)
        mtf_note = f"{bias_15} ({score_15}%)"
        if bias_15 != raw_bias:
            mtf_aligned = False
            notes.append(f"15m Opposite ({bias_15})")

final_bias = raw_bias if (score >= min_score and mtf_aligned) else "WAIT"

now_utc = datetime.now(timezone.utc)
now_ist = now_utc.astimezone(IST)

# ---------- KPI Row ----------
k1, k2, k3, k4 = st.columns(4)
card_cls = "call-card" if final_bias == "CALL" else "put-card" if final_bias == "PUT" else "wait-card"
with k1:
    st.markdown(
        f'<div class="signal-card {card_cls}">{final_bias} ({score}%)<br>'
        f'<span style="font-size:0.75rem;font-weight:500;">15m: {mtf_note}</span></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.metric("Enter Time (IST)", now_ist.strftime("%I:%M %p IST"))
with k3:
    st.metric("Live Price", f"{last_price:.5f}" if "JPY" not in pair else f"{last_price:.3f}")
with k4:
    st.metric("RSI (14)", f"{last_rsi:.2f}")

if notes:
    st.caption("Checks: " + " | ".join(notes))

# ---------- Generate Trade Button ----------
if st.button("GENERATE TRADE", type="primary", use_container_width=True):
    if final_bias == "WAIT":
        st.warning(f"Signal `WAIT ({score}%)` hai — Min Score `{min_score}` ya 15m alignment match nahi hua.")
    else:
        st.session_state.queue.append({
            "time_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
            "pair": pair,
            "tf": tf,
            "bias": final_bias,
            "score": score,
            "price": round(last_price, 3 if "JPY" in pair else 5),
        })
        st.success(f"Queued: **{pair}** | `{tf}` | **{final_bias}** ({score}%)")

# ---------- Candlestick Chart ----------
plot_df = df.tail(80)
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=plot_df.index,
    open=plot_df["Open"], high=plot_df["High"],
    low=plot_df["Low"], close=plot_df["Close"],
    name=pair,
    increasing_line_color="#00e68a",
    decreasing_line_color="#ff5c5c",
))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA9"], mode="lines", name="EMA 9", line=dict(color="#38bdf8", width=1.4)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA21"], mode="lines", name="EMA 21", line=dict(color="#f59e0b", width=1.4)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#c084fc", width=1.6)))

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    height=420,
    margin=dict(l=10, r=10, t=25, b=10),
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

# ---------- Active Queue (WIN / LOSS / DROP) ----------
if st.session_state.queue:
    st.markdown("### Active Trade Queue")
    for idx, item in enumerate(list(st.session_state.queue)):
        qc1, qc2, qc3, qc4 = st.columns([3.5, 1, 1, 1])
        qc1.write(f"**{item['pair']}** | `{item['tf']}` | **{item['bias']}** ({item['score']}%) @ `{item['price']}`")
        if qc2.button("WIN", key=f"win_{idx}", use_container_width=True):
            row = {
                "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "pair": item["pair"], "tf": item["tf"], "bias": item["bias"],
                "score": item["score"], "price": item["price"], "result": "WIN",
            }
            st.session_state.logs = pd.concat([st.session_state.logs, pd.DataFrame([row])], ignore_index=True)
            save_logs()
            st.session_state.queue.pop(idx)
            st.rerun()
        if qc3.button("LOSS", key=f"loss_{idx}", use_container_width=True):
            row = {
                "settled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "pair": item["pair"], "tf": item["tf"], "bias": item["bias"],
                "score": item["score"], "price": item["price"], "result": "LOSS",
            }
            st.session_state.logs = pd.concat([st.session_state.logs, pd.DataFrame([row])], ignore_index=True)
            save_logs()
            st.session_state.queue.pop(idx)
            st.rerun()
        if qc4.button("DROP", key=f"drop_{idx}", use_container_width=True):
            st.session_state.queue.pop(idx)
            st.rerun()

# ---------- Trade Logs & Backup ----------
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
    csv_bytes = logs_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Daily CSV", data=csv_bytes, file_name="v2_trade_logs.csv", mime="text/csv")
