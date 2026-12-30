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
        border-radius: 10px;
        font-weight: 700;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .call-card { background: rgba(0, 200, 117, 0.14); color: #00e68a; border-color: #00c875; }
    .put-card  { background: rgba(255, 75, 75, 0.14);  color: #ff6b6b; border-color: #ff4b4b; }
    .wait-card { background: rgba(255, 193, 7, 0.12);  color: #ffd166; border-color: #f4a261; }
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
PAIR_LIST = list(PAIRS.keys())
MODE_OPTIONS = ["ALL (Scanner)"] + PAIR_LIST

LOG_FILE = "v2_trade_logs.csv"
IST = timezone(timedelta(hours=5, minutes=30))
EMPTY_LOGS = pd.DataFrame(columns=["settled_utc", "pair", "tf", "bias", "score", "price", "result"])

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

def score_signal(df: pd.DataFrame) -> tuple[str, int, list[str], bool]:
    if len(df) < 60:
        return "WAIT", 50, ["Insufficient candles"], False

    # Use last CLOSED candle (iloc[-2]) vs prior (iloc[-3]) to avoid live wick flip
    c = df.iloc[-2]
    p = df.iloc[-3]
    notes = []

    bull = 45
    bear = 45

    ema_bull = c["EMA9"] > c["EMA21"] > c["EMA50"]
    ema_bear = c["EMA9"] < c["EMA21"] < c["EMA50"]
    if ema_bull:
        bull += 20
        notes.append("EMA 9>21>50 Bullish")
    elif ema_bear:
        bear += 20
        notes.append("EMA 9<21<50 Bearish")
    else:
        notes.append("EMA Mixed")

    if c["MACD_HIST"] > 0 and c["MACD_HIST"] > p["MACD_HIST"]:
        bull += 14
        notes.append("MACD Expanding Up")
    elif c["MACD_HIST"] < 0 and c["MACD_HIST"] < p["MACD_HIST"]:
        bear += 14
        notes.append("MACD Expanding Down")

    rsi = float(c["RSI"])
    if 54 <= rsi <= 69:
        bull += 12
    elif 31 <= rsi <= 46:
        bear += 12

    body = abs(c["Close"] - c["Open"])
    atr = float(c["ATR"]) if not np.isnan(c["ATR"]) else 0.0
    if atr > 0 and body < atr * 0.35:
        bull -= 16
        bear -= 16
        notes.append("Weak Body / Doji")
    elif c["Close"] > c["Open"]:
        bull += 6
    else:
        bear += 6

    # Hard exhaustion guards
    block_call = rsi > 70 or (not ema_bull and bull < bear)
    block_put = rsi < 30 or (not ema_bear and bear < bull)

    if bull >= bear:
        bias = "CALL"
        score = int(min(96, max(40, bull)))
        if rsi > 70:
            notes.append("RSI Overbought Guard")
        valid_dir = not block_call and ema_bull
    else:
        bias = "PUT"
        score = int(min(96, max(40, bear)))
        if rsi < 30:
            notes.append("RSI Oversold Guard")
        valid_dir = not block_put and ema_bear

    return bias, score, notes, valid_dir

def evaluate_pair(p_name: str, tf_val: str, min_sc: int, use_mtf_flag: bool) -> dict | None:
    ticker = PAIRS[p_name]
    df = fetch_candles(ticker, tf_val)
    if df.empty:
        return None

    raw_bias, score, notes, valid_dir = score_signal(df)
    last_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_price
    price_diff = last_price - prev_price
    price_pct = (price_diff / prev_price * 100) if prev_price else 0.0
    last_rsi = float(df["RSI"].iloc[-2]) if len(df) >= 2 else float(df["RSI"].iloc[-1])

    mtf_note = "Off"
    mtf_aligned = True
    if use_mtf_flag and tf_val != "15m":
        df_15 = fetch_candles(ticker, "15m")
        if not df_15.empty:
            bias_15, score_15, _, valid_15 = score_signal(df_15)
            mtf_note = f"{bias_15} ({score_15}%)"
            if bias_15 != raw_bias or not valid_15:
                mtf_aligned = False
                notes.append(f"15m Mismatch ({bias_15})")

    final_bias = raw_bias if (valid_dir and score >= min_sc and mtf_aligned) else "WAIT"
    return {
        "pair": p_name,
        "df": df,
        "raw_bias": raw_bias,
        "final_bias": final_bias,
        "score": score,
        "notes": notes,
        "price": last_price,
        "price_diff": price_diff,
        "price_pct": price_pct,
        "rsi": last_rsi,
        "mtf_note": mtf_note,
    }

def play_sound_beep():
    components.html(
        """
        <script>
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            const ctx = new AudioCtx();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.value = 920;
            gain.gain.value = 0.09;
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            setTimeout(() => { osc.stop(); ctx.close(); }, 240);
        } catch (e) {}
        </script>
        """,
        height=0,
    )

def trigger_signal_popup(pair_name: str, bias: str, score: int, tf_val: str, price_str: str, sound_enabled: bool):
    if bias not in ("CALL", "PUT"):
        return
    alert_key = f"{pair_name}|{bias}|{tf_val}|{score}"
    icon = "🟢" if bias == "CALL" else "🔴"
    banner_cls = "call-banner" if bias == "CALL" else "put-banner"
    st.session_state.active_popup_banner = {
        "cls": banner_cls,
        "text": f"{icon} SIGNAL ALERT: {pair_name} ({tf_val}) → {bias} ({score}%) @ {price_str}",
    }
    if st.session_state.last_alert_key != alert_key:
        st.session_state.last_alert_key = alert_key
        st.toast(f"{icon} {pair_name} ({tf_val}) → {bias} ({score}%) @ {price_str}", icon="🚨")
        if sound_enabled:
            play_sound_beep()

def save_logs():
    st.session_state.logs.to_csv(LOG_FILE, index=False)

def fmt_price(pair: str, val: float) -> str:
    return f"{val:.3f}" if "JPY" in pair else f"{val:.5f}"

# ---------- Header ----------
st.markdown("## V2 Manual Trade Desk")
st.caption("ALL Scanner + Manual | 8 Clickable Live Rate Boxes | Strict Closed-Candle Filter | Toast + Beep")

# ---------- Top Controls ----------
c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
with c1:
    mode = st.selectbox(
        "Pair / Mode",
        MODE_OPTIONS,
        index=MODE_OPTIONS.index(st.session_state.selected_mode),
        key="mode_select",
    )
    st.session_state.selected_mode = mode
with c2:
    tf = st.selectbox("Timeframe", ["5m", "15m", "1m"], index=0)
with c3:
    min_score = st.selectbox("Min Score", [72, 78, 84, 90], index=2)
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
        active_mark = "● " if p_name == mode else ""
        label = f"{active_mark}{p_name}  {fmt_price(p_name, cur_p)}  {arrow}{chg_pct:+.2f}%"
    else:
        active_mark = "● " if p_name == mode else ""
        label = f"{active_mark}{p_name}  --"

    with box_cols[i % 4]:
        if st.button(label, key=f"box_{p_name}", use_container_width=True):
            st.session_state.selected_mode = p_name
            st.rerun()

# ---------- Strategy Guards + Pop-up Sound Toggle ----------
g1, g2, g3 = st.columns([1.2, 1.0, 2.2])
with g1:
    use_mtf = st.checkbox("15m Trend Filter (Recommended)", value=True)
with g2:
    sound_alert = st.checkbox("Sound Beep", value=True)
with g3:
    st.markdown(
        '<div class="rule-box">📌 <b>Rules:</b> Non-OTC hi lo • Closed-candle + EMA + RSI guard • '
        '1 slot = 1 trade • 2 consecutive LOSS par stop.</div>',
        unsafe_allow_html=True,
    )

# Active Top Alert Banner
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

if tf == "1m":
    st.warning("⚠️ `1m` active hai — wick/spread spikes zyada hote hain. `5m` ya `15m` safer hai.")

logs_df = st.session_state.logs
if len(logs_df) >= 2 and list(logs_df["result"].tail(2)) == ["LOSS", "LOSS"]:
    st.error("🛑 **2 Consecutive LOSS!** Rule ke hisab se abhi session pause karke CSV backup download karo.")

now_utc = datetime.now(timezone.utc)
now_ist = now_utc.astimezone(IST)

# ---------- Scanner Helper ----------
def run_all_scan():
    rows = []
    best_valid = None
    for p_name in PAIR_LIST:
        ev = evaluate_pair(p_name, tf, min_score, use_mtf)
        if not ev:
            continue
        rows.append({
            "Pair": p_name,
            "Price": fmt_price(p_name, ev["price"]),
            "Change %": f"{ev['price_pct']:+.2f}%",
            f"{tf} Bias": ev["raw_bias"],
            "Score": ev["score"],
            "15m": ev["mtf_note"],
            "Action": ev["final_bias"],
        })
        if ev["final_bias"] in ("CALL", "PUT"):
            if best_valid is None or ev["score"] > best_valid["score"]:
                best_valid = ev

    if rows:
        df_scan = pd.DataFrame(rows)
        action_rank = {"CALL": 0, "PUT": 1, "WAIT": 2}
        df_scan["_r"] = df_scan["Action"].map(action_rank).fillna(3)
        df_scan = df_scan.sort_values(by=["_r", "Score"], ascending=[True, False]).drop(columns=["_r"])
        st.session_state.scan_results = df_scan

    if best_valid:
        trigger_signal_popup(
            best_valid["pair"],
            best_valid["final_bias"],
            best_valid["score"],
            tf,
            fmt_price(best_valid["pair"], best_valid["price"]),
            sound_alert,
        )

# ---------- ALL (Scanner) Mode vs Manual Pair Mode ----------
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
                valid = sr[sr["Action"].isin(["CALL", "PUT"])]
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

    df = ev["df"]
    final_bias = ev["final_bias"]
    score = ev["score"]
    last_price = ev["price"]
    price_diff = ev["price_diff"]
    price_pct = ev["price_pct"]
    last_rsi = ev["rsi"]
    mtf_note = ev["mtf_note"]
    notes = ev["notes"]

    trigger_signal_popup(mode, final_bias, score, tf, fmt_price(mode, last_price), sound_alert)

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
        st.metric("Enter Time (IST)", now_ist.strftime("%I:%M:%S %p IST"))
    with k3:
        st.metric(
            "Live Price",
            fmt_price(mode, last_price),
            delta=f"{price_diff:+.5f} ({price_pct:+.2f}%)" if "JPY" not in mode else f"{price_diff:+.3f} ({price_pct:+.2f}%)",
        )
    with k4:
        st.metric("RSI (14 - Closed)", f"{last_rsi:.2f}")

    if notes:
        st.caption("Checks: " + " | ".join(notes))

    # ---------- Generate Trade Button ----------
    if st.button("GENERATE TRADE", type="primary", use_container_width=True):
        if final_bias == "WAIT":
            st.warning(f"Signal `WAIT ({score}%)` hai — Closed-candle EMA/RSI/Min Score `{min_score}` ya 15m match nahi hua.")
        else:
            st.session_state.queue.append({
                "time_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "pair": mode,
                "tf": tf,
                "bias": final_bias,
                "score": score,
                "price": round(last_price, 3 if "JPY" in mode else 5),
            })
            st.success(f"Queued: **{mode}** | `{tf}` | **{final_bias}** ({score}%)")

    # ---------- Candlestick Chart ----------
    plot_df = df.tail(80)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df["Open"], high=plot_df["High"],
        low=plot_df["Low"], close=plot_df["Close"],
        name=mode,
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

# ---------- Active Queue ----------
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
    csv_bytes = logs_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Daily CSV", data=csv_bytes, file_name="v2_trade_logs.csv", mime="text/csv")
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
