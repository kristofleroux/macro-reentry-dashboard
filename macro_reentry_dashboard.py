"""
Macro Re-entry Dashboard — cautious DCA signal tool
====================================================

Purpose
-------
A Streamlit dashboard that converts a macro/technical checklist into a cautious
risk regime and DCA suggestion for broad ETFs such as MSCI World, S&P 500 and
Nasdaq. It is NOT financial advice.

Install
-------
pip install streamlit yfinance pandas numpy plotly

Run
---
streamlit run macro_reentry_dashboard.py

Notes
-----
- Uses Yahoo Finance via yfinance. Some macro tickers/proxies may fail depending
  on your region/data availability.
- Defaults are EU/Belgium-friendly UCITS examples, but you can replace tickers.
- The score is intentionally conservative: it prefers base-building and breadth
  confirmation over buying the first bounce.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


st.set_page_config(page_title="Macro Re-entry Dashboard", layout="wide")


DEFAULT_TICKERS = {
    "MSCI World UCITS proxy": "IWDA.AS",      # iShares Core MSCI World UCITS Acc
    "S&P 500 UCITS proxy": "CSPX.AS",         # iShares Core S&P 500 UCITS Acc
    "Nasdaq 100 UCITS proxy": "CNDX.AS",      # iShares Nasdaq 100 UCITS Acc
    "Russell 2000 / small caps proxy": "IWM", # US proxy, useful for breadth/risk-on
    "Equal-weight S&P 500 proxy": "RSP",      # US proxy
    "VIX": "^VIX",
    "US 10Y yield": "^TNX",
    "US 2Y yield": "^IRX",                   # imperfect short-rate proxy
    "Dollar index": "DX-Y.NYB",
    "Oil WTI": "CL=F",
    "Gold": "GC=F",
    "High yield bond ETF proxy": "HYG",
    "Investment grade bond ETF proxy": "LQD",
}


@dataclass
class Signal:
    name: str
    value: str
    score: float
    weight: float
    explanation: str


def download_prices(tickers: List[str], period: str = "2y") -> pd.DataFrame:
    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()

    close = pd.DataFrame()
    for t in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                close[t] = raw[(t, "Close")]
            else:
                close[t] = raw["Close"]
        except Exception:
            continue
    return close.dropna(how="all")


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(5, n // 3)).mean()


def latest_valid(s: pd.Series) -> Optional[float]:
    s = s.dropna()
    if s.empty:
        return None
    return float(s.iloc[-1])


def pct_from_high(s: pd.Series, window: int = 252) -> Optional[float]:
    s = s.dropna()
    if len(s) < 20:
        return None
    high = s.tail(window).max()
    if high == 0 or np.isnan(high):
        return None
    return float((s.iloc[-1] / high - 1) * 100)


def trend_signal(name: str, prices: pd.Series, weight: float = 1.0) -> Signal:
    p = prices.dropna()
    if len(p) < 220:
        return Signal(name, "insufficient data", 0.0, weight, "Not enough history.")

    ma50 = sma(p, 50)
    ma200 = sma(p, 200)
    last = p.iloc[-1]
    ma50_last = ma50.iloc[-1]
    ma200_last = ma200.iloc[-1]
    ma200_20ago = ma200.iloc[-21] if len(ma200.dropna()) > 25 else np.nan

    above_200 = last > ma200_last
    ma50_above_200 = ma50_last > ma200_last
    ma200_rising = ma200_last > ma200_20ago if not np.isnan(ma200_20ago) else False

    score = 0
    score += 35 if above_200 else 0
    score += 35 if ma50_above_200 else 0
    score += 30 if ma200_rising else 0

    value = f"price {last:.2f}, 50DMA {ma50_last:.2f}, 200DMA {ma200_last:.2f}"
    explanation = (
        "Healthy re-entry prefers price above a rising 200DMA and 50DMA above 200DMA. "
        "This avoids buying only the first bounce."
    )
    return Signal(name, value, score / 100, weight, explanation)


def drawdown_signal(name: str, prices: pd.Series, weight: float = 0.8) -> Signal:
    dd = pct_from_high(prices, 252)
    if dd is None:
        return Signal(name, "insufficient data", 0.0, weight, "Not enough data.")

    # Conservative: no discount = mediocre; deep panic + stabilization is useful,
    # but drawdown alone is not enough.
    if dd > -5:
        score = 0.25
        label = "little discount"
    elif dd > -15:
        score = 0.45
        label = "mild correction"
    elif dd > -30:
        score = 0.70
        label = "meaningful correction"
    else:
        score = 0.85
        label = "crash-level discount"

    return Signal(
        name,
        f"{dd:.1f}% from 1Y high ({label})",
        score,
        weight,
        "Drawdown creates opportunity, but should be combined with trend/breadth confirmation.",
    )


def ratio_trend_signal(name: str, numerator: pd.Series, denominator: pd.Series, weight: float = 1.0) -> Signal:
    df = pd.concat([numerator, denominator], axis=1).dropna()
    if len(df) < 220:
        return Signal(name, "insufficient data", 0.0, weight, "Not enough ratio history.")
    ratio = df.iloc[:, 0] / df.iloc[:, 1]
    return trend_signal(name, ratio, weight)


def vix_signal(vix: pd.Series, weight: float = 0.8) -> Signal:
    last = latest_valid(vix)
    if last is None:
        return Signal("VIX stress", "n/a", 0.0, weight, "VIX data unavailable.")
    if last < 18:
        score, regime = 0.75, "calm"
    elif last < 25:
        score, regime = 0.55, "watchful"
    elif last < 35:
        score, regime = 0.30, "stress"
    else:
        score, regime = 0.15, "panic"
    return Signal("VIX stress", f"{last:.1f} ({regime})", score, weight, "Lower VIX supports gradual DCA; high VIX means wait for base-building.")


def yield_signal(y10: pd.Series, y2_proxy: pd.Series, weight: float = 0.9) -> Signal:
    y10_last = latest_valid(y10)
    y2_last = latest_valid(y2_proxy)
    if y10_last is None or y2_last is None:
        return Signal("Yield curve / rates", "n/a", 0.0, weight, "Yield data unavailable.")

    # ^TNX is 10Y*10; ^IRX is 13-week bill*100-ish, not true 2Y.
    ten = y10_last / 10.0
    short = y2_last / 10.0
    curve = ten - short

    # Rate stress proxy: 10Y too high is bad for equities; positive curve helps.
    score = 0.5
    if curve > 0.25:
        score += 0.25
    elif curve < -0.25:
        score -= 0.20
    if ten < 4.25:
        score += 0.20
    elif ten > 5.0:
        score -= 0.20
    score = max(0, min(1, score))

    return Signal(
        "Yield curve / rates",
        f"10Y≈{ten:.2f}%, short proxy≈{short:.2f}%, curve≈{curve:.2f}pp",
        score,
        weight,
        "Healthier risk-on usually wants easing short rates, less inversion and no renewed long-yield shock.",
    )


def credit_signal(hyg: pd.Series, lqd: pd.Series, weight: float = 1.0) -> Signal:
    # Proxy: HYG/LQD ratio rising = credit risk appetite improving.
    return ratio_trend_signal("Credit appetite HYG/LQD", hyg, lqd, weight)


def compute_score(signals: List[Signal]) -> Tuple[float, str, str]:
    total_weight = sum(s.weight for s in signals if not math.isnan(s.score))
    if total_weight == 0:
        return 0.0, "UNKNOWN", "Not enough data."
    score = sum(s.score * s.weight for s in signals) / total_weight

    if score < 0.35:
        regime = "DEFENSIVE / WAIT"
        action = "Build cash/T-bills/MMF, only tiny DCA if your plan requires it. Avoid aggressive Nasdaq/S&P re-entry."
    elif score < 0.55:
        regime = "CAUTIOUS WATCHLIST"
        action = "Small DCA only. Prefer World/value/quality over Nasdaq. Wait for breadth and trend confirmation."
    elif score < 0.70:
        regime = "GRADUAL DCA"
        action = "Resume staged DCA into World/S&P. Nasdaq only modestly. Keep cash reserve."
    else:
        regime = "RISK-ON CONFIRMATION"
        action = "Structural re-entry is improving. Increase DCA tranches, but avoid going all-in at once."
    return score, regime, action


def dca_plan(score: float, cash_to_deploy: float, risk_profile: str) -> pd.DataFrame:
    multiplier = {"Very defensive": 0.4, "Balanced": 0.65, "Aggressive": 0.9}[risk_profile]
    deploy_pct = max(0.0, min(0.8, score * multiplier))
    deploy_now = cash_to_deploy * deploy_pct
    keep_cash = cash_to_deploy - deploy_now

    # suggested split within deployed amount
    if score < 0.55:
        split = {"World ETF": 0.65, "S&P 500": 0.25, "Nasdaq 100": 0.10}
    elif score < 0.70:
        split = {"World ETF": 0.55, "S&P 500": 0.30, "Nasdaq 100": 0.15}
    else:
        split = {"World ETF": 0.45, "S&P 500": 0.35, "Nasdaq 100": 0.20}

    rows = [{"Bucket": k, "Suggested amount": round(deploy_now * v, 2)} for k, v in split.items()]
    rows.append({"Bucket": "Keep in cash/T-bills/MMF", "Suggested amount": round(keep_cash, 2)})
    return pd.DataFrame(rows)


def make_chart(prices: pd.Series, title: str) -> go.Figure:
    p = prices.dropna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.index, y=p, name="Price", mode="lines"))
    fig.add_trace(go.Scatter(x=p.index, y=sma(p, 50), name="50DMA", mode="lines"))
    fig.add_trace(go.Scatter(x=p.index, y=sma(p, 200), name="200DMA", mode="lines"))
    fig.update_layout(title=title, height=420, margin=dict(l=10, r=10, t=45, b=10))
    return fig


st.title("Macro Re-entry Dashboard")
st.caption("Voorzichtige indicatie voor DCA-herinstap in World / S&P 500 / Nasdaq. Geen financieel advies.")

with st.sidebar:
    st.header("Instellingen")
    cash_to_deploy = st.number_input("Cash die je eventueel wil inzetten (€)", min_value=0.0, value=10000.0, step=1000.0)
    risk_profile = st.selectbox("Risicoprofiel", ["Very defensive", "Balanced", "Aggressive"], index=0)
    period = st.selectbox("Historiek", ["1y", "2y", "5y"], index=1)

    st.subheader("ETF tickers")
    world_ticker = st.text_input("World ETF", DEFAULT_TICKERS["MSCI World UCITS proxy"])
    sp_ticker = st.text_input("S&P 500 ETF", DEFAULT_TICKERS["S&P 500 UCITS proxy"])
    nasdaq_ticker = st.text_input("Nasdaq 100 ETF", DEFAULT_TICKERS["Nasdaq 100 UCITS proxy"])

    st.subheader("Macro proxies")
    small_ticker = st.text_input("Small cap proxy", DEFAULT_TICKERS["Russell 2000 / small caps proxy"])
    equal_ticker = st.text_input("Equal-weight S&P proxy", DEFAULT_TICKERS["Equal-weight S&P 500 proxy"])
    vix_ticker = st.text_input("VIX", DEFAULT_TICKERS["VIX"])
    y10_ticker = st.text_input("US 10Y yield", DEFAULT_TICKERS["US 10Y yield"])
    y2_ticker = st.text_input("Short yield proxy", DEFAULT_TICKERS["US 2Y yield"])
    hyg_ticker = st.text_input("High yield proxy", DEFAULT_TICKERS["High yield bond ETF proxy"])
    lqd_ticker = st.text_input("Investment grade proxy", DEFAULT_TICKERS["Investment grade bond ETF proxy"])

all_tickers = list(dict.fromkeys([
    world_ticker, sp_ticker, nasdaq_ticker, small_ticker, equal_ticker,
    vix_ticker, y10_ticker, y2_ticker, hyg_ticker, lqd_ticker,
]))

with st.spinner("Data downloaden via yfinance..."):
    prices = download_prices(all_tickers, period=period)

if prices.empty:
    st.error("Geen data ontvangen. Controleer internetverbinding/tickers.")
    st.stop()

signals: List[Signal] = []
for label, ticker in [("World trend", world_ticker), ("S&P 500 trend", sp_ticker), ("Nasdaq trend", nasdaq_ticker)]:
    if ticker in prices:
        signals.append(trend_signal(label, prices[ticker], 1.2))
        signals.append(drawdown_signal(label.replace("trend", "drawdown"), prices[ticker], 0.6))

if small_ticker in prices and sp_ticker in prices:
    signals.append(ratio_trend_signal("Small caps vs S&P 500", prices[small_ticker], prices[sp_ticker], 0.8))
if equal_ticker in prices and sp_ticker in prices:
    signals.append(ratio_trend_signal("Equal-weight vs cap-weight S&P", prices[equal_ticker], prices[sp_ticker], 0.8))
if vix_ticker in prices:
    signals.append(vix_signal(prices[vix_ticker], 0.8))
if y10_ticker in prices and y2_ticker in prices:
    signals.append(yield_signal(prices[y10_ticker], prices[y2_ticker], 0.9))
if hyg_ticker in prices and lqd_ticker in prices:
    signals.append(credit_signal(prices[hyg_ticker], prices[lqd_ticker], 1.0))

score, regime, action = compute_score(signals)

col1, col2, col3 = st.columns(3)
col1.metric("Macro re-entry score", f"{score*100:.0f}/100")
col2.metric("Regime", regime)
col3.metric("Profiel", risk_profile)

st.info(action)
st.warning(
    "Gebruik dit als checklist, niet als automatisch handelssysteem. Herbalanceer volgens je risicoprofiel, fiscaliteit en liquiditeitsnoden."
)

st.subheader("Voorzichtige DCA-indicatie")
st.dataframe(dca_plan(score, cash_to_deploy, risk_profile), use_container_width=True)

st.subheader("Signal checklist")
sig_df = pd.DataFrame([
    {
        "Signal": s.name,
        "Value": s.value,
        "Score": round(s.score * 100, 0),
        "Weight": s.weight,
        "Why it matters": s.explanation,
    }
    for s in signals
])
st.dataframe(sig_df, use_container_width=True)

st.subheader("Charts")
tabs = st.tabs(["World", "S&P 500", "Nasdaq", "Credit/Breadth"])
with tabs[0]:
    if world_ticker in prices:
        st.plotly_chart(make_chart(prices[world_ticker], f"World ETF — {world_ticker}"), use_container_width=True)
with tabs[1]:
    if sp_ticker in prices:
        st.plotly_chart(make_chart(prices[sp_ticker], f"S&P 500 — {sp_ticker}"), use_container_width=True)
with tabs[2]:
    if nasdaq_ticker in prices:
        st.plotly_chart(make_chart(prices[nasdaq_ticker], f"Nasdaq 100 — {nasdaq_ticker}"), use_container_width=True)
with tabs[3]:
    if hyg_ticker in prices and lqd_ticker in prices:
        ratio = (prices[hyg_ticker] / prices[lqd_ticker]).dropna()
        st.plotly_chart(make_chart(ratio, "Credit appetite proxy — HYG/LQD"), use_container_width=True)
    if small_ticker in prices and sp_ticker in prices:
        ratio = (prices[small_ticker] / prices[sp_ticker]).dropna()
        st.plotly_chart(make_chart(ratio, "Small caps vs S&P 500"), use_container_width=True)

st.subheader("Manual override checklist")
st.markdown(
    """
Gebruik naast de score altijd deze kwalitatieve vragen:

- Is de marktbreedte beter, of stijgen enkel Nvidia/Microsoft/megacap AI?
- Dalen credit spreads en funding stress, of loopt kredietrisico op?
- Is de yield-curve normalisatie gezond, of komt ze door recessiepaniek?
- Is AI-capex nog rationeel, of komen er tekenen van datacenter/semiconductor overbuild?
- Zijn olie/energie en geopolitiek onder controle?
- Heb je nog genoeg cash/T-bills/MMF over als de markt nog eens 20% zakt?

Een goede herinstap is meestal: capitulatie → bodemvorming → breadth expansion → hogere bodems → stijgende 200DMA.
    """
)

st.caption("© 2026 — educational tool. Not investment, tax or legal advice.")
