"""US Equity Sector Monitor — Streamlit app.

Sector-picker version of the Oil & Gas Equity Monitor:
pick one of 11 FMP sectors, the app pulls that sector's active-stock
universe live from the FMP screener, then serves the same 7 sections
+ 5 screeners. Data: Financial Modeling Prep (stable API).

Deploy: push to GitHub, deploy on Streamlit Community Cloud,
set FMP_API_KEY in the app's Secrets.
"""

import os
import re
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ----------------------------------------------------------------- config
st.set_page_config(page_title="US Equity Sector Monitor", page_icon="📈", layout="wide")

BASE = "https://financialmodelingprep.com/stable"
YTD_FROM = "2025-12-29"          # last trading day of 2025 (YTD base)
STALE_DAYS = 20                  # prune names whose last quote is older than this

SECTORS = [
    # (FMP sector name, benchmark SPDR, approx active-stock count Jul-2026)
    ("Technology", "XLK", 835),
    ("Financial Services", "XLF", 1348),
    ("Healthcare", "XLV", 1082),
    ("Industrials", "XLI", 733),
    ("Consumer Cyclical", "XLY", 514),
    ("Consumer Defensive", "XLP", 238),
    ("Energy", "XLE", 263),
    ("Basic Materials", "XLB", 286),
    ("Real Estate", "XLRE", 242),
    ("Communication Services", "XLC", 240),
    ("Utilities", "XLU", 137),
]
SECTOR_ETF = dict((s, e) for s, e, _ in SECTORS)

SPDRS = [
    ("XLK", "Technology"), ("XLV", "Health Care"), ("XLE", "Energy"),
    ("XLF", "Financials"), ("XLI", "Industrials"), ("XLY", "Consumer Discretionary"),
    ("XLP", "Consumer Staples"), ("XLB", "Materials"), ("XLU", "Utilities"),
    ("XLRE", "Real Estate"), ("XLC", "Communication Svcs"),
]

SECKW = {
    "Energy": r"(oil|crude|natural ?gas|natgas|lng|opec|wti|brent|petroleum|refin|shale|drilling|rig count|pipeline|barrel|gasoline|diesel|energy)",
    "Technology": r"(semiconductor|chip|software|cloud|artificial intelligence|\bAI\b|data ?cent(er|re)|cyber|saas|hardware|\btech\b)",
    "Healthcare": r"(fda|drug|pharma|biotech|clinical|trial|vaccine|medical|health|medicare|medicaid|hospital)",
    "Financial Services": r"(bank|\bfed\b|interest rate|credit|loan|insur|brokerage|asset manage|fintech|treasury yield|capital markets)",
    "Industrials": r"(manufactur|aerospace|defense|airline|rail|freight|logistics|construction|machinery|industrial|infrastructure)",
    "Consumer Cyclical": r"(retail|consumer spending|e-?commerce|automaker|\bauto\b|apparel|restaurant|travel|hotel|housing|homebuilder)",
    "Consumer Defensive": r"(grocery|food|beverage|tobacco|household products|staples|supermarket|packaged food)",
    "Basic Materials": r"(mining|copper|gold|steel|aluminum|lithium|chemical|fertilizer|commodit|materials)",
    "Real Estate": r"(reit|real estate|property|commercial real|housing|rent|office vacanc|mortgage)",
    "Communication Services": r"(telecom|streaming|media|advertising|social media|broadband|wireless|5g|entertainment)",
    "Utilities": r"(utilit|electric|power grid|renewable|solar|wind|nuclear|water utility|rate case)",
}

API_KEY = st.secrets.get("FMP_API_KEY", os.environ.get("FMP_API_KEY", ""))


# ----------------------------------------------------------------- FMP client
def fmp_get(path, params=None, retries=3):
    """GET a stable-API endpoint. Retries 429s with backoff. Raises on failure
    so @st.cache_data never caches a bad load (lesson from the oil & gas app)."""
    p = dict(params or {})
    p["apikey"] = API_KEY
    last = None
    for i in range(retries):
        try:
            r = requests.get(f"{BASE}/{path}", params=p, timeout=25)
        except Exception as e:
            last = f"network error: {e}"
            time.sleep(1 + i)
            continue
        if r.status_code == 429:
            wait = 0
            try:
                wait = int(r.headers.get("Retry-After", "0") or 0)
            except ValueError:
                pass
            time.sleep(min(wait or (2 ** i + 1), 30))
            last = "rate limited (429)"
            continue
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:180]}"
            time.sleep(1 + i)
            continue
        try:
            return r.json()
        except Exception as e:
            last = f"bad JSON: {e}"
            time.sleep(1)
    raise RuntimeError(f"FMP {path} failed after {retries} tries — {last}")


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


@st.cache_data(ttl=3600, show_spinner=False)
def load_universe(sector: str):
    rows = fmp_get("company-screener", {
        "sector": sector, "isActivelyTrading": "true",
        "isEtf": "false", "isFund": "false", "limit": 5000,
    })
    rows = [r for r in (rows or []) if r.get("symbol") and (r.get("price") or 0) > 0]
    if not rows:
        raise RuntimeError(f"screener returned no rows for sector {sector}")
    rows.sort(key=lambda r: r.get("marketCap") or 0, reverse=True)
    return pd.DataFrame([{
        "symbol": r["symbol"], "name": r.get("companyName", ""),
        "industry": r.get("industry") or "Other",
        "exchange": r.get("exchangeShortName", ""),
        "marketCap": r.get("marketCap") or 0,
    } for r in rows])


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_stocks():
    """All active US common stocks across every sector (for cross-sector pair correlation)."""
    rows = fmp_get("company-screener", {"isActivelyTrading": "true", "isEtf": "false",
                                        "isFund": "false", "limit": 10000})
    rows = [r for r in (rows or []) if r.get("symbol") and (r.get("price") or 0) > 0]
    rows.sort(key=lambda r: r.get("marketCap") or 0, reverse=True)
    return pd.DataFrame([{
        "symbol": r["symbol"], "name": r.get("companyName", ""),
        "sector": r.get("sector") or "", "marketCap": r.get("marketCap") or 0,
    } for r in rows])


@st.cache_data(ttl=300, show_spinner=False)
def get_quotes(symbols: tuple):
    """Batch quotes with single-symbol fallback. Returns (dict, missing-list)."""
    out, missing = {}, []
    for group in chunks(list(symbols), 50):
        data = None
        try:
            data = fmp_get("batch-quote", {"symbols": ",".join(group)}, retries=2)
        except Exception:
            data = None
        if isinstance(data, list) and data:
            for q in data:
                if q.get("symbol"):
                    out[q["symbol"]] = q
            continue
        for s in group:  # fallback: single-symbol mode
            try:
                d = fmp_get("quote", {"symbol": s}, retries=2)
                if isinstance(d, list) and d:
                    out[s] = d[0]
                else:
                    missing.append(s)
            except Exception:
                missing.append(s)
            time.sleep(0.05)
    if not out:
        raise RuntimeError("no quotes returned (rate limit? bad key?)")
    missing += [s for s in symbols if s not in out and s not in missing]
    return out, sorted(set(missing))


@st.cache_data(ttl=1800, show_spinner=False)
def hist_light(symbol: str, from_date: str):
    """EOD price history (light), newest first: [{date, price, volume}, ...]."""
    d = fmp_get("historical-price-eod/light", {"symbol": symbol, "from": from_date})
    if isinstance(d, dict):
        d = d.get("historical", [])
    return d or []


@st.cache_data(ttl=1800, show_spinner=False)
def hist_range(symbol: str, from_date: str, to_date: str):
    """EOD price history (light) between two dates, newest first."""
    d = fmp_get("historical-price-eod/light",
                {"symbol": symbol, "from": from_date, "to": to_date})
    if isinstance(d, dict):
        d = d.get("historical", [])
    return d or []


@st.cache_data(ttl=1800, show_spinner=False)
def hist_full(symbol: str, from_date: str):
    d = fmp_get("historical-price-eod/full", {"symbol": symbol, "from": from_date})
    if isinstance(d, dict):
        d = d.get("historical", [])
    return d or []


@st.cache_data(ttl=3600, show_spinner=False)
def key_metrics_annual(symbol: str, limit: int = 10):
    return fmp_get("key-metrics", {"symbol": symbol, "period": "annual", "limit": limit}) or []


@st.cache_data(ttl=3600, show_spinner=False)
def key_metrics_ttm(symbol: str):
    d = fmp_get("key-metrics-ttm", {"symbol": symbol}) or []
    return d[0] if d else {}


@st.cache_data(ttl=86400, show_spinner=False)
def dividends_company(symbol: str):
    d = fmp_get("dividends", {"symbol": symbol, "limit": 60}) or []
    if isinstance(d, dict):
        d = d.get("historical", [])
    return d


@st.cache_data(ttl=900, show_spinner=False)
def stock_news(symbols: tuple, limit: int = 60, from_date: str = None):
    p = {"symbols": ",".join(symbols), "limit": limit}
    if from_date:
        p["from"] = from_date
    return fmp_get("news/stock", p) or []


@st.cache_data(ttl=900, show_spinner=False)
def general_news(limit: int = 60):
    return fmp_get("news/general-latest", {"limit": limit}) or []


@st.cache_data(ttl=3600, show_spinner=False)
def mergers_latest():
    return fmp_get("mergers-acquisitions-latest", {"page": 0, "limit": 100}) or []


@st.cache_data(ttl=600, show_spinner=False)
def commodity_quotes():
    for path in ("batch-commodity-quotes", "commodities-quotes"):
        try:
            d = fmp_get(path, retries=2)
            if isinstance(d, list) and d:
                return d
        except Exception:
            continue
    return []


# ----------------------------------------------------------------- math helpers
def ytd_from(h):
    if not h:
        return None
    newest, oldest = h[0].get("price"), h[-1].get("price")
    return (newest / oldest - 1) * 100 if oldest else None


def wk_from(h):
    if not h or len(h) < 6:
        return None
    now, wk = h[0].get("price"), h[5].get("price")
    return (now / wk - 1) * 100 if wk else None


def sma(s, p):
    return s.rolling(p).mean()


def ema(s, p):
    return s.ewm(span=p, adjust=False).mean()


def rsi(close, p=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(close, f=12, s=26, sig=9):
    line = ema(close, f) - ema(close, s)
    signal = ema(line, sig)
    return line, signal, line - signal


def obv(close, vol):
    return (np.sign(close.diff().fillna(0)) * vol).cumsum()


def lreg_slope(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) < 2:
        return 0.0
    x = np.arange(len(a))
    return float(np.polyfit(x, a, 1)[0])


def find_sr(high, low, cur, lr=5):
    """Nearest pivot support/resistance over a ±lr-bar window."""
    highs, lows = list(high), list(low)
    Rs, Ss = [], []
    for i in range(lr, len(highs) - lr):
        win_h = highs[i - lr:i + lr + 1]
        win_l = lows[i - lr:i + lr + 1]
        if highs[i] >= max(win_h):
            Rs.append(highs[i])
        if lows[i] <= min(win_l):
            Ss.append(lows[i])
    res = min([v for v in Rs if v > cur], default=max(highs))
    sup = max([v for v in Ss if v < cur], default=min(lows))
    return sup, res


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    if n < 3:
        return None
    a, b = a[:n], b[:n]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def pct_fmt(v, d=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}%"


def cap_fmt(v):
    if not v:
        return "–"
    return f"${v/1e9:.1f}B" if v >= 1e9 else f"${v/1e6:.0f}M"


def daily_returns(prices):
    p = np.asarray(prices, float)
    return (p[1:] / p[:-1] - 1) * 100


UP, DOWN, FLAT = "🟢", "🔴", "⚪"


def run_pair_analysis(A_SYM, B_SYM, start_d, end_d, roll_w):
    """Pair-correlation analysis — shared by Section 8 and the first-layer cross-sector page."""
    if A_SYM == B_SYM:
        st.warning("Pick two different assets.")
        return
    if start_d >= end_d:
        st.warning("Start date must be before end date.")
        return
    try:
        HA = hist_range(A_SYM, start_d.isoformat(), end_d.isoformat())
        HB = hist_range(B_SYM, start_d.isoformat(), end_d.isoformat())
    except Exception as e:
        st.error(f"History load failed: {e}")
        HA, HB = [], []
    PA = {r["date"]: r["price"] for r in HA if r.get("price")}
    PB = {r["date"]: r["price"] for r in HB if r.get("price")}
    common = sorted(set(PA) & set(PB))
    if len(common) < max(roll_w + 5, 20):
        st.warning(f"Only {len(common)} overlapping trading days in this window — "
                   "not enough for a reliable read. Widen the dates or check the tickers "
                   f"(A returned {len(PA)} days, B returned {len(PB)} days).")
        return
    pa = np.array([PA[dd] for dd in common], float)
    pb = np.array([PB[dd] for dd in common], float)
    ra = pa[1:] / pa[:-1] - 1
    rb = pb[1:] / pb[:-1] - 1
    c = corr(ra * 100, rb * 100)
    var_b = float(np.var(rb))
    beta = float(np.cov(ra, rb)[0, 1] / var_b) if var_b > 0 else None
    alpha_ann = (float(np.mean(ra)) - beta * float(np.mean(rb))) * 252 * 100 if beta is not None else None
    cum_a = (pa[-1] / pa[0] - 1) * 100
    cum_b = (pb[-1] / pb[0] - 1) * 100
    vol_a = float(np.std(ra) * np.sqrt(252) * 100)
    vol_b = float(np.std(rb) * np.sqrt(252) * 100)
    ratio = pa / pb

    k = st.columns(6)
    k[0].metric("Daily-return correlation", "–" if c is None else f"{c:.2f}")
    k[1].metric(f"Beta ({A_SYM} vs {B_SYM})", "–" if beta is None else f"{beta:.2f}")
    k[2].metric("Alpha (ann.)", "–" if alpha_ann is None else f"{alpha_ann:+.1f}%")
    k[3].metric(f"{A_SYM} return / vol", f"{cum_a:+.1f}%", f"vol {vol_a:.0f}%",
                delta_color="off")
    k[4].metric(f"{B_SYM} return / vol", f"{cum_b:+.1f}%", f"vol {vol_b:.0f}%",
                delta_color="off")
    k[5].metric("Overlapping days", len(common))

    cc1, cc2 = st.columns(2)
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=common, y=pa / pa[0] * 100, name=A_SYM,
                            line=dict(color="#0b6b53", width=1.5)))
    f1.add_trace(go.Scatter(x=common, y=pb / pb[0] * 100, name=B_SYM,
                            line=dict(color="#0e7490", width=1.5)))
    f1.update_layout(height=320, title="Performance, indexed to 100 at window start",
                     margin=dict(l=10, r=10, t=35, b=10),
                     legend=dict(orientation="h", y=1.08))
    cc1.plotly_chart(f1, use_container_width=True)

    f2 = go.Figure(go.Scatter(x=rb * 100, y=ra * 100, mode="markers",
                              marker=dict(size=4, color="#0e7490", opacity=.5),
                              name="daily returns"))
    if beta is not None:
        xs = np.linspace(float(np.min(rb)) * 100, float(np.max(rb)) * 100, 20)
        a0 = (float(np.mean(ra)) - beta * float(np.mean(rb))) * 100
        f2.add_trace(go.Scatter(x=xs, y=beta * xs + a0, mode="lines",
                                line=dict(color="#c0392b", width=1.5),
                                name=f"OLS: β={beta:.2f}"))
    f2.update_layout(height=320, title=f"Daily-return scatter: {A_SYM} vs {B_SYM}",
                     xaxis_title=f"{B_SYM} daily %", yaxis_title=f"{A_SYM} daily %",
                     margin=dict(l=10, r=10, t=35, b=10),
                     legend=dict(orientation="h", y=1.08))
    cc2.plotly_chart(f2, use_container_width=True)

    cc3, cc4 = st.columns(2)
    rc = pd.Series(ra).rolling(roll_w).corr(pd.Series(rb))
    f3 = go.Figure(go.Scatter(x=common[1:], y=rc, line=dict(color="#9333ea", width=1.4)))
    f3.add_hline(y=0, line=dict(color="#94a3b8", dash="dot"))
    if c is not None:
        f3.add_hline(y=c, line=dict(color="#0b6b53", dash="dash"),
                     annotation_text=f"full-window {c:.2f}")
    f3.update_layout(height=300, title=f"Rolling {roll_w}-day correlation",
                     yaxis=dict(range=[-1, 1]),
                     margin=dict(l=10, r=10, t=35, b=10))
    cc3.plotly_chart(f3, use_container_width=True)

    r_mean, r_std = float(np.mean(ratio)), float(np.std(ratio))
    f4 = go.Figure()
    f4.add_trace(go.Scatter(x=common, y=ratio, name="ratio",
                            line=dict(color="#0e7490", width=1.4)))
    f4.add_hline(y=r_mean, line=dict(color="#94a3b8", dash="dash"),
                 annotation_text="mean")
    f4.add_hline(y=r_mean + 2 * r_std, line=dict(color="rgba(192,57,43,.5)", dash="dot"),
                 annotation_text="+2σ")
    f4.add_hline(y=r_mean - 2 * r_std, line=dict(color="rgba(19,122,75,.5)", dash="dot"),
                 annotation_text="−2σ")
    f4.update_layout(height=300, title=f"Price ratio {A_SYM} / {B_SYM} "
                     f"(now {ratio[-1]:.3f}, z-score "
                     f"{((ratio[-1]-r_mean)/r_std if r_std else 0):+.1f})",
                     margin=dict(l=10, r=10, t=35, b=10))
    cc4.plotly_chart(f4, use_container_width=True)
    st.caption("Correlation is on daily % returns (Pearson). Beta/alpha from OLS of A's "
               "daily returns on B's; alpha annualized ×252. The ratio z-score flags "
               "pair-trade-style stretch vs the window mean. Educational analysis, "
               "not investment advice.")


# ----------------------------------------------------------------- sector picker
if "sector" not in st.session_state:
    st.session_state.sector = None
    st.session_state.topn = 300

if not API_KEY:
    st.error("No FMP API key found. Add `FMP_API_KEY = \"...\"` to Streamlit secrets "
             "(app Settings → Secrets) or set the FMP_API_KEY environment variable.")
    st.stop()

if st.session_state.sector is None:
    st.title("📈 US Equity Sector Monitor")
    st.caption("Pick a sector — the app builds its universe live from the FMP stock screener "
               "(actively-trading US common stocks, ETFs/funds excluded), then serves the full monitor: "
               "price filter, peers, historical valuation, technicals, sector-relative analysis, news, "
               "sector performance and 5 screeners.")
    st.session_state.topn = st.selectbox(
        "Universe size (largest by market cap)", [50, 100, 200, 300, 500, 0], index=3,
        format_func=lambda v: "All names (slow on big sectors)" if v == 0 else f"Top {v}")
    st.write("")
    cols = st.columns(3)
    for i, (name, etf, cnt) in enumerate(SECTORS):
        with cols[i % 3]:
            if st.button(f"**{name}**\n\n{cnt:,} active stocks · benchmark {etf}",
                         key=f"pick_{etf}", use_container_width=True):
                st.session_state.sector = name
                st.rerun()
    st.divider()
    if st.button("🔗 **Cross-sector Pair Correlation** — compare any two US stocks or ETFs "
                 "across sectors, no sector universe needed", use_container_width=True):
        st.session_state.sector = "__PAIR__"
        st.rerun()
    st.stop()

# ----------------------------------------------------------------- cross-sector pair page
if st.session_state.sector == "__PAIR__":
    hl, hr = st.columns([6, 1.6])
    hl.title("🔗 Pair Correlation — all sectors")
    if hr.button("⟲ Back to sector picker"):
        st.session_state.sector = None
        st.rerun()
    try:
        ALL = load_all_stocks()
    except Exception as e:
        st.error(f"Could not load the all-sector stock list: {e}")
        st.stop()
    ETF_NAMES = dict(SPDRS)
    ETF_NAMES["SPY"] = "S&P 500"
    etf_opts = ["SPY"] + [s for s, _ in SPDRS]
    names = dict(zip(ALL["symbol"], ALL["name"]))
    sec_map = dict(zip(ALL["symbol"], ALL["sector"]))
    opts = etf_opts + ALL["symbol"].tolist()
    st.caption(f"{len(ALL):,} active US stocks across all sectors (sorted by market cap), plus the "
               "11 sector SPDRs and SPY — the dropdowns are searchable. Type any other FMP ticker "
               "in the override boxes.")

    def _pfmt_all(s):
        if s in ETF_NAMES:
            return f"{s} · {ETF_NAMES[s]} (ETF)"
        return f"{s} · {names.get(s, s)} · {sec_map.get(s, '')}"

    c1, c2 = st.columns(2)
    a_sel = c1.selectbox("Asset A", opts, index=0, key="xpair_a", format_func=_pfmt_all)
    b_sel = c2.selectbox("Asset B", opts, index=1, key="xpair_b", format_func=_pfmt_all)
    a_txt = c1.text_input("…or type any ticker for A (overrides)", "", key="xpair_a_txt")
    b_txt = c2.text_input("…or type any ticker for B (overrides)", "", key="xpair_b_txt")
    d1, d2, d3 = st.columns(3)
    start_d = d1.date_input("Start date", value=(datetime.now() - timedelta(days=365)).date(),
                            max_value=datetime.now().date(), key="xpair_from")
    end_d = d2.date_input("End date", value=datetime.now().date(),
                          max_value=datetime.now().date(), key="xpair_to")
    roll_w = d3.selectbox("Rolling-correlation window (days)", [20, 30, 60, 90], index=1,
                          key="xpair_roll")
    if st.button("Analyze pair", type="primary", key="xpair_go"):
        run_pair_analysis((a_txt.strip().upper() or a_sel), (b_txt.strip().upper() or b_sel),
                          start_d, end_d, roll_w)
    st.stop()

SECTOR = st.session_state.sector
ETF = SECTOR_ETF[SECTOR]
TOPN = st.session_state.topn
KWRE = re.compile(SECKW.get(SECTOR, r"."), re.I)

# ----------------------------------------------------------------- load universe + quotes
hl, hr1, hr2 = st.columns([6, 1.2, 1.2])
hl.title(f"📈 {SECTOR} Equity Monitor")
if hr1.button("🔄 Refresh data"):
    st.cache_data.clear()
    st.rerun()
if hr2.button("⟲ Change sector"):
    st.session_state.sector = None
    for k in ("returns", "benchytd"):
        st.session_state.pop(k, None)
    st.rerun()

try:
    UNI = load_universe(SECTOR)
except Exception as e:
    st.error(f"Could not load the {SECTOR} universe from the FMP screener: {e}")
    st.stop()

total_names = len(UNI)
if TOPN:
    UNI = UNI.head(TOPN).copy()

try:
    QUOTES, MISSING = get_quotes(tuple(UNI["symbol"]) + (ETF, "SPY"))
except Exception as e:
    st.error(f"Quote load failed: {e} — hit 🔄 Refresh in a minute (FMP rate limit).")
    st.stop()

# self-prune stale/delisted names (FMP sometimes serves years-old quotes)
ts = [QUOTES[s].get("timestamp") for s in UNI["symbol"] if s in QUOTES and QUOTES[s].get("timestamp")]
max_ts = max(ts) if ts else time.time()
cutoff = max_ts - STALE_DAYS * 86400
LIVE = [s for s in UNI["symbol"]
        if s in QUOTES and (QUOTES[s].get("timestamp") or 0) >= cutoff and (QUOTES[s].get("price") or 0) > 0]
LIVE_SET = set(LIVE)
UNI_LIVE = UNI[UNI["symbol"].isin(LIVE_SET)].reset_index(drop=True)
dropped = len(UNI) - len(UNI_LIVE)

st.caption(f"Live · {datetime.now():%Y-%m-%d %H:%M} · universe {len(UNI_LIVE)} of {total_names} active "
           f"{SECTOR} names (top by market cap) · {dropped} stale/delisted pruned · benchmark {ETF} · data: FMP")
if MISSING:
    with st.expander(f"⚠️ {len(MISSING)} tickers returned no quote this load (not pruned — will retry)"):
        st.write(", ".join(MISSING))


def q(s):
    return QUOTES.get(s, {})


def top_by_cap(n):
    return sorted(LIVE, key=lambda s: q(s).get("marketCap") or 0, reverse=True)[:n]


def industry_of(s):
    r = UNI_LIVE[UNI_LIVE["symbol"] == s]
    return r["industry"].iloc[0] if len(r) else ""


def name_of(s):
    r = UNI_LIVE[UNI_LIVE["symbol"] == s]
    return r["name"].iloc[0] if len(r) else s


def pick_stock(label, key):
    opts = sorted(LIVE)
    return st.selectbox(label, opts, key=key,
                        format_func=lambda s: f"{s} · {name_of(s)}")


# ----------------------------------------------------------------- section nav
SECTIONS = ["1 · Price", "2 · Peers", "3 · Hist. Val", "4 · Technical",
            "5 · vs Sector/Mkt", "6 · News", "7 · Sector", "8 · Pair Corr",
            "★ Screeners", "⚙ Diagnostics"]
section = st.radio("Section", SECTIONS, horizontal=True, key="nav",
                   label_visibility="collapsed")
st.divider()


# ============================================================ 1 · PRICE FILTER
if section == "1 · Price":
    st.subheader("Section 1 · Price Filter")
    st.caption("Daily returns, 52-week position and moving-average distance load instantly from quotes. "
               f"Weekly & YTD returns (and YTD vs {ETF}/SPY) need one history call per name — load them below.")

    c1, c2, c3 = st.columns([2, 2, 2])
    flt = c1.text_input("Filter ticker / name", "")
    inds = ["All industries"] + sorted(UNI_LIVE["industry"].unique().tolist())
    ind_pick = c2.selectbox("Industry", inds)
    rets = st.session_state.get("returns", {})
    bench = st.session_state.get("benchytd", {})

    if c3.button(f"Load weekly & YTD returns ({len(LIVE)} calls)", type="primary",
                 disabled=bool(rets)):
        prog = st.progress(0.0, text="loading benchmark history…")
        bench = {}
        for key, sym in (("ETF", ETF), ("SPY", "SPY")):
            try:
                bench[key] = ytd_from(hist_light(sym, YTD_FROM))
            except Exception:
                bench[key] = None
        new = {}
        for i, s in enumerate(LIVE):
            try:
                h = hist_light(s, YTD_FROM)
                if h:
                    new[s] = {"ytd": ytd_from(h), "wk": wk_from(h)}
            except Exception:
                pass
            if i % 5 == 0 or i == len(LIVE) - 1:
                prog.progress((i + 1) / len(LIVE), text=f"loading returns… {i+1} / {len(LIVE)}")
        st.session_state["returns"] = new
        st.session_state["benchytd"] = bench
        prog.empty()
        rets = new
        st.success(f"Returns loaded · benchmarks {ETF} {pct_fmt(bench.get('ETF'))}, SPY {pct_fmt(bench.get('SPY'))}")

    rows = []
    for _, u in UNI_LIVE.iterrows():
        s = u["symbol"]
        qq = q(s)
        r = rets.get(s, {})
        p52 = None
        if qq.get("yearHigh") and qq.get("yearLow") and qq["yearHigh"] != qq["yearLow"]:
            p52 = (qq["price"] - qq["yearLow"]) / (qq["yearHigh"] - qq["yearLow"]) * 100
        row = {
            "Ticker": s, "Name": u["name"], "Industry": u["industry"],
            "Price": qq.get("price"), "Daily%": qq.get("changePercentage"),
            "Weekly%": r.get("wk"), "YTD%": r.get("ytd"),
            "Volume": qq.get("volume"),
            f"YTD−{ETF}": (r["ytd"] - bench["ETF"]) if r.get("ytd") is not None and bench.get("ETF") is not None else None,
            "YTD−SPY": (r["ytd"] - bench["SPY"]) if r.get("ytd") is not None and bench.get("SPY") is not None else None,
            "52w pos": p52,
            "vs50d": (qq["price"] / qq["priceAvg50"] - 1) * 100 if qq.get("priceAvg50") else None,
            "vs200d": (qq["price"] / qq["priceAvg200"] - 1) * 100 if qq.get("priceAvg200") else None,
            "Mkt cap": qq.get("marketCap"),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    if flt:
        f = flt.upper()
        df = df[df["Ticker"].str.contains(f, na=False) | df["Name"].str.upper().str.contains(f, na=False)]
    if ind_pick != "All industries":
        df = df[df["Industry"] == ind_pick]
    df = df.sort_values("Daily%", ascending=False, na_position="last")
    st.dataframe(
        df, use_container_width=True, height=560, hide_index=True,
        column_config={
            "Price": st.column_config.NumberColumn(format="%.2f"),
            "Daily%": st.column_config.NumberColumn(format="%+.1f%%"),
            "Weekly%": st.column_config.NumberColumn(format="%+.1f%%"),
            "YTD%": st.column_config.NumberColumn(format="%+.1f%%"),
            f"YTD−{ETF}": st.column_config.NumberColumn(format="%+.1f%%"),
            "YTD−SPY": st.column_config.NumberColumn(format="%+.1f%%"),
            "52w pos": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "vs50d": st.column_config.NumberColumn(format="%+.1f%%"),
            "vs200d": st.column_config.NumberColumn(format="%+.1f%%"),
            "Volume": st.column_config.NumberColumn(format="%d"),
            "Mkt cap": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption("Click a column header to sort. 52w pos: 0% = at 52-week low, 100% = at 52-week high.")


# ============================================================ 2 · PEERS
elif section == "2 · Peers":
    st.subheader("Section 2 · Peer Comparison")
    st.caption("Valuation vs peers = same industry (FMP classification) + up to 10 closest market caps.")
    t = pick_stock("Stock", "peer_pick")
    if st.button("Compare", key="peer_go"):
        ind = industry_of(t)
        mc = q(t).get("marketCap") or 0
        cand = [s for s in LIVE if s != t and industry_of(s) == ind and (q(s).get("marketCap") or 0) > 0]
        if mc > 0:
            cand.sort(key=lambda s: abs(np.log((q(s)["marketCap"]) / mc)))
        peers = [t] + cand[:10]
        data = {}
        prog = st.progress(0.0)
        for i, s in enumerate(peers):
            try:
                data[s] = key_metrics_ttm(s)
            except Exception:
                pass
            prog.progress((i + 1) / len(peers))
        prog.empty()
        if t not in data or not data[t]:
            st.error("No TTM metrics available for this stock.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Spot price", f"{q(t).get('price', 0):,.2f}", pct_fmt(q(t).get("changePercentage")))
            k2.metric("Industry", ind or "–")
            k3.metric("Market cap", cap_fmt(mc))
            k4.metric("Same-industry peers", len(data) - 1)
            defs = [("EV / EBITDA", "evToEBITDATTM", 1, "x", False),
                    ("FCF yield %", "freeCashFlowYieldTTM", 100, "%", True),
                    ("Net Debt / EBITDA", "netDebtToEBITDATTM", 1, "x", False),
                    ("ROE %", "returnOnEquityTTM", 100, "%", True)]
            tbl = []
            for s in peers:
                m = data.get(s) or {}
                tbl.append({
                    "Ticker": s + (" ★" if s == t else ""),
                    "Mkt cap": cap_fmt(q(s).get("marketCap")),
                    "EV/EBITDA": m.get("evToEBITDATTM"),
                    "FCF yield %": (m.get("freeCashFlowYieldTTM") or np.nan) * 100,
                    "NetDebt/EBITDA": m.get("netDebtToEBITDATTM"),
                    "ROE %": (m.get("returnOnEquityTTM") or np.nan) * 100,
                })
            fig = go.Figure()
            for row_i, (nm, key, mult, suf, good_high) in enumerate(defs):
                vals = [(data.get(s) or {}).get(key) for s in peers]
                vals = [v * mult if v is not None else None for v in vals]
                xs = [v for v in vals if v is not None and np.isfinite(v)]
                if not xs:
                    continue
                fig.add_trace(go.Scatter(x=xs, y=[nm] * len(xs), mode="markers",
                                         marker=dict(color="#9aa7b3", size=8), showlegend=False))
                me = vals[0]
                if me is not None and np.isfinite(me):
                    fig.add_trace(go.Scatter(x=[me], y=[nm], mode="markers",
                                             marker=dict(color="#0b6b53", size=14, symbol="diamond"),
                                             name=t, showlegend=(row_i == 0)))
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="peer range (grey) · selected stock (green)")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pd.DataFrame(tbl), hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f")
                                        for c in ("EV/EBITDA", "FCF yield %", "NetDebt/EBITDA", "ROE %")})


# ============================================================ 3 · HISTORICAL VALUATION
elif section == "3 · Hist. Val":
    st.subheader("Section 3 · Historical Valuation")
    st.caption("Where each valuation metric sits today (TTM) versus its own 5-year high, low and average.")
    t = pick_stock("Stock", "hist_pick")
    if st.button("Analyze", key="hist_go"):
        try:
            ann = key_metrics_annual(t, 6)[:5]
            ttm = key_metrics_ttm(t)
        except Exception as e:
            st.error(str(e))
            ann, ttm = [], {}
        if not ann or not ttm:
            st.warning("Not enough history for this name.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric("Spot price", f"{q(t).get('price', 0):,.2f}")
            k2.metric("Years of history", len(ann))
            k3.metric("Latest FY", str(ann[0].get("fiscalYear", "–")))
            defs = [("EV / EBITDA", "evToEBITDA", "evToEBITDATTM", 1, "x"),
                    ("FCF yield %", "freeCashFlowYield", "freeCashFlowYieldTTM", 100, "%"),
                    ("Net Debt / EBITDA", "netDebtToEBITDA", "netDebtToEBITDATTM", 1, "x"),
                    ("ROE %", "returnOnEquity", "returnOnEquityTTM", 100, "%")]
            out = []
            for nm, k, tk, mult, suf in defs:
                hist = [y.get(k) for y in ann if y.get(k) is not None]
                hist = [v * mult for v in hist if np.isfinite(v)]
                spot = ttm.get(tk)
                spot = spot * mult if spot is not None else None
                if not hist or spot is None:
                    out.append({"Metric": nm, "5y Low": None, "5y Avg": None, "5y High": None,
                                "Spot (TTM)": spot, "Position in range": None})
                    continue
                lo, hi, avg = min(hist), max(hist), sum(hist) / len(hist)
                pos = (spot - lo) / ((hi - lo) or 1) * 100
                out.append({"Metric": nm, "5y Low": lo, "5y Avg": avg, "5y High": hi,
                            "Spot (TTM)": spot, "Position in range": max(0, min(100, pos))})
            st.dataframe(pd.DataFrame(out), hide_index=True, use_container_width=True,
                         column_config={
                             "5y Low": st.column_config.NumberColumn(format="%.1f"),
                             "5y Avg": st.column_config.NumberColumn(format="%.1f"),
                             "5y High": st.column_config.NumberColumn(format="%.1f"),
                             "Spot (TTM)": st.column_config.NumberColumn(format="%.1f"),
                             "Position in range": st.column_config.ProgressColumn(
                                 format="%.0f%%", min_value=0, max_value=100),
                         })
            st.caption("Position 0% = 5-year low, 100% = 5-year high. "
                       "For EV/EBITDA and Net Debt/EBITDA a LOW position is cheap/strong; "
                       "for FCF yield and ROE a HIGH position is attractive.")


# ============================================================ 4 · TECHNICAL
elif section == "4 · Technical":
    st.subheader("Section 4 · Technical Analysis")
    c1, c2 = st.columns([3, 1])
    t = c1.selectbox("Stock", sorted(LIVE), key="tech_pick",
                     format_func=lambda s: f"{s} · {name_of(s)}")
    win = c2.selectbox("Window", [180, 365, 730, 1095, 1825, 3650], index=1,
                       format_func=lambda d: {180: "6 months", 365: "1 year", 730: "2 years",
                                              1095: "3 years", 1825: "5 years", 3650: "10 years"}[d])
    if st.button("Run", key="tech_go"):
        from_d = (datetime.now() - timedelta(days=win)).strftime("%Y-%m-%d")
        try:
            h = hist_full(t, from_d)
        except Exception as e:
            st.error(str(e))
            h = []
        h = list(reversed(h))  # oldest first
        if len(h) < 30:
            st.warning("Not enough history.")
        else:
            d = pd.DataFrame(h)
            close = d["close"].astype(float)
            high = d.get("high", close).astype(float)
            low = d.get("low", close).astype(float)
            open_ = d.get("open", close).astype(float)
            vol = d.get("volume", pd.Series(0, index=d.index)).astype(float)
            n = len(close)
            cur = close.iloc[-1]
            m20, m50, m200 = sma(close, 20), sma(close, 50), sma(close, 200)
            e21 = ema(close, 21)
            RS = rsi(close)
            md_line, md_sig, md_hist = macd(close)
            OB = obv(close, vol)
            sup, res_ = find_sr(high, low, cur)
            x = np.arange(n)
            slope, inter = np.polyfit(x, close, 1)
            trend = slope * x + inter
            dev = float(np.max(np.abs(close.values - trend)))

            k = st.columns(5)
            k[0].metric("Last", f"{cur:,.2f}")
            k[1].metric("vs 50d MA", pct_fmt((cur / m50.iloc[-1] - 1) * 100 if m50.iloc[-1] else None))
            k[2].metric("vs 200d MA", pct_fmt((cur / m200.iloc[-1] - 1) * 100 if pd.notna(m200.iloc[-1]) else None))
            k[3].metric("RSI(14)", f"{RS.iloc[-1]:.0f}")
            k[4].metric("Trend", "Up" if slope > 0 else "Down")

            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=d["date"], open=open_, high=high, low=low, close=close,
                                         name=t, increasing_line_color="#137a4b",
                                         decreasing_line_color="#c0392b"))
            for series, nm, color, dash in ((m20, "MA20", "#0e7490", None), (m50, "MA50", "#0b6b53", None),
                                            (m200, "MA200", "#9333ea", None), (e21, "EMA21", "#e11d48", "dot")):
                fig.add_trace(go.Scatter(x=d["date"], y=series, name=nm,
                                         line=dict(color=color, width=1.1, dash=dash)))
            fig.add_hline(y=res_, line=dict(color="rgba(192,57,43,.65)", dash="dash"),
                          annotation_text=f"R {res_:,.2f}")
            fig.add_hline(y=sup, line=dict(color="rgba(19,122,75,.65)", dash="dash"),
                          annotation_text=f"S {sup:,.2f}")
            fig.add_trace(go.Scatter(x=d["date"], y=trend, name="Trend",
                                     line=dict(color="#94a3b8", width=1, dash="dash")))
            fig.add_trace(go.Scatter(x=d["date"], y=trend + dev, name="Channel +",
                                     line=dict(color="rgba(148,163,184,.35)", width=1), showlegend=False))
            fig.add_trace(go.Scatter(x=d["date"], y=trend - dev, name="Channel −", fill="tonexty",
                                     fillcolor="rgba(148,163,184,.06)",
                                     line=dict(color="rgba(148,163,184,.35)", width=1), showlegend=False))
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_rangeslider_visible=False,
                              legend=dict(orientation="h", y=1.05))
            st.plotly_chart(fig, use_container_width=True)

            cc = st.columns(3)
            f1 = go.Figure(go.Scatter(x=d["date"], y=RS, line=dict(color="#0e7490", width=1.3)))
            f1.add_hline(y=70, line=dict(color="rgba(192,57,43,.5)", dash="dot"))
            f1.add_hline(y=30, line=dict(color="rgba(19,122,75,.5)", dash="dot"))
            f1.update_layout(height=180, margin=dict(l=5, r=5, t=25, b=5), title="RSI (14)",
                             yaxis=dict(range=[0, 100]))
            cc[0].plotly_chart(f1, use_container_width=True)
            f2 = go.Figure()
            f2.add_trace(go.Bar(x=d["date"], y=md_hist,
                                marker_color=["rgba(19,122,75,.5)" if v >= 0 else "rgba(192,57,43,.5)"
                                              for v in md_hist]))
            f2.add_trace(go.Scatter(x=d["date"], y=md_line, line=dict(color="#10161d", width=1.2)))
            f2.add_trace(go.Scatter(x=d["date"], y=md_sig, line=dict(color="#e11d48", width=1.2)))
            f2.update_layout(height=180, margin=dict(l=5, r=5, t=25, b=5), title="MACD (12,26,9)",
                             showlegend=False)
            cc[1].plotly_chart(f2, use_container_width=True)
            f3 = go.Figure(go.Scatter(x=d["date"], y=OB, fill="tozeroy",
                                      line=dict(color="#7c3aed", width=1.3),
                                      fillcolor="rgba(124,58,237,.08)"))
            f3.update_layout(height=180, margin=dict(l=5, r=5, t=25, b=5), title="On-Balance Volume")
            cc[2].plotly_chart(f3, use_container_width=True)

            # indicator read
            ma_sig = 1 if pd.notna(m200.iloc[-1]) and cur > m200.iloc[-1] else (-1 if pd.notna(m200.iloc[-1]) else 0)
            cross = ("golden (50≥200)" if m50.iloc[-1] >= m200.iloc[-1] else "death (50<200)") \
                if pd.notna(m50.iloc[-1]) and pd.notna(m200.iloc[-1]) else "n/a"
            ema_sig = 1 if cur > e21.iloc[-1] else -1
            ema_up = lreg_slope(e21.tail(20)) > 0
            rv = RS.iloc[-1]
            rsi_score = -0.6 if rv > 70 else (0.6 if rv < 30 else (rv - 50) / 30)
            macd_sig = 1 if md_line.iloc[-1] >= md_sig.iloc[-1] else -1
            hist_up = md_hist.iloc[-1] > md_hist.iloc[-2]
            obv_slope = lreg_slope(OB.tail(20))
            obv_sig = 1 if obv_slope > 0 else (-1 if obv_slope < 0 else 0)
            score = ma_sig + ema_sig + rsi_score + macd_sig + obv_sig
            stance = "Bullish" if score >= 1.5 else ("Bearish" if score <= -1.5 else "Neutral / mixed")
            badge = UP if score >= 1.5 else (DOWN if score <= -1.5 else FLAT)

            def line(icon, nm, txt):
                st.markdown(f"{icon} **{nm}** — {txt}")

            st.markdown("#### Indicator analysis")
            line(UP if ma_sig > 0 else DOWN, "Moving Averages (20/50/200)",
                 f"price is {'above' if ma_sig > 0 else 'below'} the 200-day; alignment: {cross}.")
            line(UP if ema_sig > 0 else DOWN, "EMA (21)",
                 f"price is {'above' if ema_sig > 0 else 'below'} the 21-day EMA and the EMA is "
                 f"{'rising — near-term momentum supportive' if ema_up else 'falling — a near-term headwind'}.")
            line(UP if rsi_score > 0.15 else (DOWN if rsi_score < -0.15 else FLAT), "RSI (14)",
                 f"{rv:.0f}/100 — " + ("overbought (>70), pullback risk elevated" if rv > 70 else
                                       "oversold (<30), watch for a bounce" if rv < 30 else
                                       "neutral 30–70 zone"))
            line(UP if macd_sig > 0 else DOWN, "MACD (12,26,9)",
                 f"MACD {'above' if macd_sig > 0 else 'below'} signal, histogram "
                 f"{'expanding' if hist_up else 'contracting'}.")
            line(UP if obv_sig > 0 else (DOWN if obv_sig < 0 else FLAT), "On-Balance Volume",
                 f"flow is {'accumulating (buyers in control)' if obv_sig > 0 else 'distributing (sellers in control)' if obv_sig < 0 else 'flat'}.")
            line(FLAT, "Support & Resistance",
                 f"nearest pivot support {sup:,.2f} ({(cur/sup-1)*100:.1f}% below price), "
                 f"resistance {res_:,.2f} ({(res_/cur-1)*100:.1f}% above).")
            st.info(f"{badge} **Overall: {stance}** (signal score {score:+.1f}). "
                    f"Key levels — support {sup:,.2f}, resistance {res_:,.2f}. "
                    "Educational technical read, not investment advice.")


# ============================================================ 5 · VS SECTOR / MARKET
elif section == "5 · vs Sector/Mkt":
    st.subheader("Section 5 · Stock vs Sector ETF & Market")
    st.caption(f"Correlation and price-ratio analysis vs {ETF} (sector benchmark) and SPY (market). "
               "The charts use whichever benchmark the stock tracks more closely."
               + (" Energy also shows the live spot 3-2-1 crack ratio." if SECTOR == "Energy" else ""))
    t = pick_stock("Stock", "mac_pick")
    if st.button("Analyze", key="mac_go"):
        from_1y = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        from_5y = (datetime.now() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        try:
            S = {r["date"]: r["price"] for r in hist_light(t, from_1y)}
            E = {r["date"]: r["price"] for r in hist_light(ETF, from_1y)}
            M = {r["date"]: r["price"] for r in hist_light("SPY", from_1y)}
        except Exception as e:
            st.error(str(e))
            S, E, M = {}, {}, {}
        if len(S) < 30:
            st.warning("Not enough overlapping history.")
        else:
            ed = sorted(dd for dd in S if dd in E)
            md = sorted(dd for dd in S if dd in M)
            cE = corr(daily_returns([S[x] for x in ed]), daily_returns([E[x] for x in ed])) if len(ed) > 10 else None
            cM = corr(daily_returns([S[x] for x in md]), daily_returns([M[x] for x in md])) if len(md) > 10 else None
            use_m = (cM is not None) and (cE is None or abs(cM) > abs(cE))
            cm_sym = "SPY" if use_m else ETF
            cm_map = M if use_m else E
            cd = md if use_m else ed
            sp = [S[x] for x in cd]
            cp = [cm_map[x] for x in cd]
            ratio = [a / b for a, b in zip(sp, cp)]
            r_now = ratio[-1]
            try:
                S5 = {r["date"]: r["price"] for r in hist_light(t, from_5y)}
                C5 = {r["date"]: r["price"] for r in hist_light(cm_sym, from_5y)}
            except Exception:
                S5, C5 = {}, {}
            rdt = sorted(dd for dd in S5 if dd in C5)
            rvals = [S5[x] / C5[x] for x in rdt]
            r_avg5 = sum(rvals) / len(rvals) if rvals else None

            k = st.columns(6 if SECTOR == "Energy" else 5)
            k[0].metric(f"Corr vs {ETF}", "–" if cE is None else f"{cE:.2f}")
            k[1].metric("Corr vs SPY", "–" if cM is None else f"{cM:.2f}")
            k[2].metric("Stronger link", "S&P 500" if use_m else ETF)
            k[3].metric(f"Px / {cm_sym} now", f"{r_now:.3f}")
            k[4].metric("Ratio 5y avg", "–" if r_avg5 is None else f"{r_avg5:.3f}")
            if SECTOR == "Energy":
                crack = None
                m = {c.get("symbol"): c for c in commodity_quotes()}
                cl = (m.get("CLUSD") or {}).get("price")
                rb = (m.get("RBUSD") or {}).get("price")
                ho = (m.get("HOUSD") or {}).get("price")
                if cl and rb and ho:
                    crack = (2 * rb + ho) / (3 * cl)
                k[5].metric("Spot 3-2-1 crack", "–" if crack is None else f"{crack:.3f}")

            c1, c2 = st.columns(2)
            sr = daily_returns(sp)
            cr = daily_returns(cp)
            f1 = go.Figure(go.Scatter(x=cr, y=sr, mode="markers",
                                      marker=dict(size=4, color="#0e7490", opacity=.55)))
            f1.update_layout(height=300, title=f"Daily-return scatter: {t} vs {cm_sym}",
                             xaxis_title=f"{cm_sym} daily %", yaxis_title=f"{t} daily %",
                             margin=dict(l=10, r=10, t=35, b=10))
            c1.plotly_chart(f1, use_container_width=True)
            f2 = go.Figure(go.Histogram(x=ratio, nbinsx=18, marker_color="#0b6b53"))
            f2.add_vline(x=r_now, line=dict(color="#c0392b", width=2),
                         annotation_text="now")
            f2.update_layout(height=300, title=f"{t} / {cm_sym} price-ratio histogram (1y)",
                             margin=dict(l=10, r=10, t=35, b=10))
            c2.plotly_chart(f2, use_container_width=True)
            if rvals:
                f3 = go.Figure()
                f3.add_trace(go.Scatter(x=rdt, y=rvals, name="Px ratio",
                                        line=dict(color="#0e7490", width=1.4)))
                f3.add_hline(y=r_avg5, line=dict(color="#94a3b8", dash="dash"),
                             annotation_text="5y avg")
                f3.update_layout(height=300, title=f"5-year price ratio: {t} / {cm_sym}",
                                 margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(f3, use_container_width=True)


# ============================================================ 6 · NEWS
elif section == "6 · News":
    st.subheader("Section 6 · News Monitor")
    t = st.selectbox("Stock news", ["— market only —"] + sorted(LIVE), key="news_pick",
                     format_func=lambda s: s if s.startswith("—") else f"{s} · {name_of(s)}")
    if st.button("Load news", key="news_go"):
        uni_set = set(LIVE)
        majors = tuple(top_by_cap(30))
        items = []
        try:
            items += stock_news(majors, 60)
        except Exception:
            pass
        try:
            for a in general_news(60):
                if KWRE.search((a.get("title") or "") + " " + (a.get("text") or "")):
                    items.append(a)
        except Exception:
            pass
        items = [a for a in items if not a.get("symbol") or a["symbol"].upper() in uni_set]
        seen, dedup = set(), []
        for a in items:
            kx = a.get("url") or a.get("title")
            if kx and kx not in seen:
                seen.add(kx)
                dedup.append(a)
        dedup.sort(key=lambda a: a.get("publishedDate") or "", reverse=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Market headlines**")
            if not dedup:
                st.caption("No headlines.")
            for a in dedup[:18]:
                st.markdown(f"[{a.get('title','(untitled)')}]({a.get('url','#')})  \n"
                            f"<small>{a.get('site') or a.get('publisher') or ''} · "
                            f"{(a.get('publishedDate') or '')[:16]}</small>", unsafe_allow_html=True)
        with c2:
            if not t.startswith("—"):
                st.markdown(f"**{t} headlines**")
                try:
                    for a in stock_news((t,), 18):
                        st.markdown(f"[{a.get('title','(untitled)')}]({a.get('url','#')})  \n"
                                    f"<small>{a.get('site') or ''} · {(a.get('publishedDate') or '')[:16]}</small>",
                                    unsafe_allow_html=True)
                except Exception as e:
                    st.error(str(e))
            else:
                st.caption("Pick a stock to see its news.")


# ============================================================ 7 · SECTOR
elif section == "7 · Sector":
    st.subheader("Section 7 · Sector Performance")
    top6 = top_by_cap(6)
    complex_map = [(ETF, f"{SECTOR} ({ETF})"), ("SPY", "S&P 500")] + [(s, s) for s in top6]
    kc = st.columns(len(complex_map))
    for i, (s, nm) in enumerate(complex_map):
        qq = QUOTES.get(s)
        if qq:
            kc[i].metric(nm, f"{qq.get('price', 0):,.2f}", pct_fmt(qq.get("changePercentage")))
        else:
            kc[i].metric(nm, "–")
    if st.button("Load sector performance charts", key="sec_go"):
        syms = [s for s, _ in complex_map] + [s for s, _ in SPDRS]
        syms = list(dict.fromkeys(syms))
        store = {}
        prog = st.progress(0.0)
        for i, s in enumerate(syms):
            try:
                h = hist_light(s, YTD_FROM)
                store[s] = h
            except Exception:
                store[s] = []
            prog.progress((i + 1) / len(syms))
        prog.empty()

        fig = go.Figure()
        colors = ["#0b6b53", "#0e7490", "#9333ea", "#c0392b", "#b7791f", "#2563eb", "#db2777", "#64748b"]
        for i, (s, nm) in enumerate(complex_map):
            h = list(reversed(store.get(s, [])))
            if not h:
                continue
            base = h[0]["price"]
            fig.add_trace(go.Scatter(x=[r["date"] for r in h],
                                     y=[r["price"] / base * 100 for r in h],
                                     name=nm, line=dict(color=colors[i % len(colors)], width=1.4)))
        fig.update_layout(height=360, title="YTD performance, indexed to 100 at 2025 year-end",
                          margin=dict(l=10, r=10, t=35, b=10),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

        def ret_row(s):
            h = store.get(s, [])
            qq = q(s) if s in QUOTES else {}
            d_ = qq.get("changePercentage")
            w_ = wk_from(h)
            y_ = ytd_from(h)
            return d_, w_, y_

        def bars(mp, title):
            labels = [s for s, _ in mp]
            names = dict(mp)
            data = {"Daily %": [], "Weekly %": [], "YTD %": []}
            for s in labels:
                d_, w_, y_ = ret_row(s)
                data["Daily %"].append(d_)
                data["Weekly %"].append(w_)
                data["YTD %"].append(y_)
            cols = st.columns(3)
            for i, key in enumerate(data):
                f = go.Figure(go.Bar(
                    x=labels, y=data[key],
                    marker_color=["#cbd5e1" if v is None else ("#137a4b" if v >= 0 else "#c0392b")
                                  for v in data[key]],
                    hovertext=[names[s] for s in labels]))
                f.update_layout(height=240, title=f"{title} — {key}",
                                margin=dict(l=5, r=5, t=35, b=5))
                cols[i].plotly_chart(f, use_container_width=True)

        bars(complex_map, f"{SECTOR} complex")
        bars(SPDRS, "S&P 500 sectors")


# ============================================================ 8 · PAIR CORRELATION
elif section == "8 · Pair Corr":
    st.subheader("Section 8 · Pair Correlation")
    st.caption("Correlation analysis between any two assets — stocks from this universe, the 11 sector "
               "SPDRs or SPY — over a window you choose. Or type any tickers FMP knows (indices, "
               "other ETFs, foreign listings).")
    ETF_NAMES = dict(SPDRS)
    ETF_NAMES["SPY"] = "S&P 500"
    etf_opts = list(dict.fromkeys([ETF, "SPY"] + [s for s, _ in SPDRS]))
    opts = etf_opts + sorted(LIVE)

    def _pfmt(s):
        return f"{s} · {ETF_NAMES[s]} (ETF)" if s in ETF_NAMES else f"{s} · {name_of(s)}"

    c1, c2 = st.columns(2)
    a_sel = c1.selectbox("Asset A", opts, index=0, key="pair_a", format_func=_pfmt)
    b_sel = c2.selectbox("Asset B", opts, index=1, key="pair_b", format_func=_pfmt)
    a_txt = c1.text_input("…or type any ticker for A (overrides)", "", key="pair_a_txt")
    b_txt = c2.text_input("…or type any ticker for B (overrides)", "", key="pair_b_txt")
    A_SYM = (a_txt.strip().upper() or a_sel)
    B_SYM = (b_txt.strip().upper() or b_sel)

    d1, d2, d3 = st.columns(3)
    start_d = d1.date_input("Start date", value=(datetime.now() - timedelta(days=365)).date(),
                            max_value=datetime.now().date(), key="pair_from")
    end_d = d2.date_input("End date", value=datetime.now().date(),
                          max_value=datetime.now().date(), key="pair_to")
    roll_w = d3.selectbox("Rolling-correlation window (days)", [20, 30, 60, 90], index=1, key="pair_roll")

    if st.button("Analyze pair", type="primary", key="pair_go"):
        run_pair_analysis(A_SYM, B_SYM, start_d, end_d, roll_w)


# ============================================================ ★ SCREENERS
elif section == "★ Screeners":
    st.subheader("Screeners")
    st.caption("Five systematic screens over the live universe, each listing its top 10. "
               "Educational screens, not investment advice.")
    screen = st.radio("Pick a screen", ["1 · Momentum", "2 · High Dividend", "3 · Value",
                                        "4 · Event-Driven", "5 · Quality Leader"],
                      horizontal=True, key="scr_pick")
    if st.button("Run screen", type="primary", key="scr_go"):
        H_FROM = (datetime.now() - timedelta(days=460)).strftime("%Y-%m-%d")
        prog = st.progress(0.0)

        # ---------- 1 · Momentum
        if screen.startswith("1"):
            cand = [s for s in LIVE if q(s).get("priceAvg200") and q(s)["price"] > q(s)["priceAvg200"]]
            above = len(cand)
            cand.sort(key=lambda s: (q(s).get("price") or 0) * (q(s).get("volume") or 0), reverse=True)
            cand = cand[:60]
            res = []
            for i, s in enumerate(cand):
                try:
                    h = list(reversed(hist_full(s, H_FROM)))
                except Exception:
                    h = []
                prog.progress((i + 1) / len(cand))
                if len(h) < 60:
                    continue
                cl = pd.Series([r["close"] for r in h], dtype=float)
                rv = rsi(cl).iloc[-1]
                if pd.isna(rv) or rv < 40 or rv > 60:
                    continue
                line_, sig_, hist_ = macd(cl)
                if line_.iloc[-1] <= sig_.iloc[-1]:
                    continue
                kdays = -1
                for kk in range(10):
                    i2 = len(cl) - 1 - kk
                    if i2 < 1:
                        break
                    if line_.iloc[i2] > sig_.iloc[i2] and line_.iloc[i2 - 1] <= sig_.iloc[i2 - 1]:
                        kdays = kk
                        break
                if kdays < 0:
                    continue
                res.append({"Ticker": s, "Name": name_of(s), "Industry": industry_of(s),
                            "Price": q(s)["price"], "Daily%": q(s).get("changePercentage"),
                            "vs 200d %": (q(s)["price"] / q(s)["priceAvg200"] - 1) * 100,
                            "RSI(14)": round(float(rv)), "MACD ↑ cross": f"{kdays}d ago",
                            "MACD hist": float(hist_.iloc[-1])})
            res.sort(key=lambda r: (int(r["MACD ↑ cross"].split("d")[0]), -r["vs 200d %"]))
            st.dataframe(pd.DataFrame(res[:10]), hide_index=True, use_container_width=True)
            st.caption(f"{len(res)} pass out of the 60 most liquid above-200d names scanned "
                       f"({above} trade above their 200-day). RSI(14) in 40–60 + MACD line crossed "
                       "above signal within 10 sessions and still above it.")

        # ---------- 2 · High Dividend
        elif screen.startswith("2"):
            dm = {}
            try:
                rws = fmp_get("company-screener", {"sector": SECTOR, "dividendMoreThan": 0.01,
                                                   "isActivelyTrading": "true", "isEtf": "false",
                                                   "isFund": "false", "limit": 2000})
                for c in rws or []:
                    if c.get("symbol"):
                        dm[c["symbol"]] = c.get("lastAnnualDividend")
            except Exception as e:
                st.warning(f"dividend screener call failed: {e}")
            NOROY = re.compile(r"royalty|trust|partners|\bl\.?p\.?\b", re.I)
            cand = []
            for s in LIVE:
                if dm.get(s) and not NOROY.search(name_of(s) or ""):
                    y = dm[s] / q(s)["price"] * 100 if q(s).get("price") else None
                    if y and y > 3:
                        cand.append((s, dm[s], y))
            cand.sort(key=lambda x: -x[2])
            cand = cand[:45]
            res = []
            for i, (s, div, y) in enumerate(cand):
                prog.progress((i + 1) / max(len(cand), 1))
                try:
                    dv = dividends_company(s)
                except Exception:
                    continue
                if not dv or len(dv) < 8:
                    continue
                by = {}
                for r in dv:
                    yr = str(r.get("date", ""))[:4]
                    if yr.isdigit():
                        by[int(yr)] = by.get(int(yr), 0) + (r.get("adjDividend") or r.get("dividend") or 0)
                now_y = datetime.now().year
                yrs = sorted(yy for yy in by if now_y - 10 <= yy < now_y)
                if len(yrs) < 4:
                    continue
                first, last = by[yrs[0]], by[yrs[-1]]
                a3 = sum(by[yy] for yy in yrs[:3]) / min(3, len(yrs))
                b3 = sum(by[yy] for yy in yrs[-3:]) / min(3, len(yrs))
                if not (b3 > a3 and last >= first):
                    continue
                cagr = ((last / first) ** (1 / (len(yrs) - 1)) - 1) * 100 if first > 0 else None
                res.append({"Ticker": s, "Name": name_of(s), "Industry": industry_of(s),
                            "Price": q(s)["price"], "Yield %": round(y, 1),
                            "Div/sh (ann.)": div, "Payout CAGR %": None if cagr is None else round(cagr, 1),
                            "History (yrs)": len(yrs)})
            res.sort(key=lambda r: -r["Yield %"])
            st.dataframe(pd.DataFrame(res[:10]), hide_index=True, use_container_width=True)
            st.caption("Yield = last indicated annual dividend ÷ price, must exceed 3%. Royalty trusts / "
                       "partners / MLPs excluded (pass-through distributions). Payout-history test: recent "
                       "3-yr average payout above earliest 3-yr average and latest full year ≥ first, over "
                       "up to 10 full years — payout growth beats a rising yield that merely reflects a "
                       "falling share price.")

        # ---------- 3 · Value
        elif screen.startswith("3"):
            cand = [s for s in LIVE if (q(s).get("marketCap") or 0) > 1e9]
            cand.sort(key=lambda s: -(q(s).get("marketCap") or 0))
            cand = cand[:60]
            res = []
            for i, s in enumerate(cand):
                prog.progress((i + 1) / len(cand))
                try:
                    ann = key_metrics_annual(s, 10)
                    ttm = key_metrics_ttm(s)
                except Exception:
                    continue
                if not ann or len(ann) < 5 or not ttm:
                    continue
                evH = [y.get("evToEBITDA") for y in ann if y.get("evToEBITDA") and y["evToEBITDA"] > 0]
                fcH = [y.get("freeCashFlowYield") for y in ann if y.get("freeCashFlowYield") is not None]
                if len(evH) < 5 or len(fcH) < 5:
                    continue
                ev, fc = ttm.get("evToEBITDATTM"), ttm.get("freeCashFlowYieldTTM")
                if not ev or ev <= 0 or fc is None:
                    continue
                pE = max(0, min(1, (ev - min(evH)) / ((max(evH) - min(evH)) or 1)))
                pF = max(0, min(1, (fc - min(fcH)) / ((max(fcH) - min(fcH)) or 1)))
                res.append({"Ticker": s, "Name": name_of(s), "Industry": industry_of(s),
                            "Mkt cap": cap_fmt(q(s).get("marketCap")),
                            "EV/EBITDA": round(ev, 1), "EV pos %": round(pE * 100),
                            "FCF yield %": round(fc * 100, 1), "FCF pos %": round(pF * 100),
                            "Screen": "pass" if (pE <= 0.35 and pF >= 0.65) else "near",
                            "_score": pF - pE})
            res.sort(key=lambda r: (r["Screen"] != "pass", -r["_score"]))
            np_ = sum(1 for r in res if r["Screen"] == "pass")
            out = pd.DataFrame(res[:10]).drop(columns=["_score"], errors="ignore")
            st.dataframe(out, hide_index=True, use_container_width=True)
            st.caption(f"{np_} strict passes: TTM EV/EBITDA in bottom 35% of the stock's own 10-yr range "
                       "AND TTM FCF yield in top 35%. pos: 0% = decade low, 100% = decade high. "
                       "'near' rows fill remaining slots by (FCF pos − EV pos). "
                       "Scanned the 60 largest names (>$1B cap, ≥5 yrs history).")

        # ---------- 4 · Event-Driven
        elif screen.startswith("4"):
            from_d = (datetime.now() - timedelta(days=31)).strftime("%Y-%m-%d")
            uni_set = set(LIVE)
            ma_hits = []
            try:
                ma_hits = [m for m in mergers_latest()
                           if str(m.get("transactionDate", "")) >= from_d
                           and (m.get("symbol") in uni_set or m.get("targetedSymbol") in uni_set)]
            except Exception:
                pass
            majors = top_by_cap(60)
            news = []
            gs = chunks(majors, 20)
            for i, g in enumerate(gs):
                try:
                    news += stock_news(tuple(g), 100, from_d)
                except Exception:
                    pass
                prog.progress((i + 1) / (len(gs) + 1))
            KW = re.compile(r"(awarded|award|wins |win |secures|contract|order (worth|valued|book)|merger|"
                            r"acquisition|acquires|to acquire|agrees to buy|to buy|takeover|buyout|bid for|"
                            r"combine|all-stock|\bFID\b|final investment decision|supply agreement|offtake|"
                            r"charter|approval|launch)", re.I)
            hits = [a for a in news if a.get("symbol") in uni_set and KW.search(a.get("title") or "")]
            by_t = {}
            for a in hits:
                by_t.setdefault(a["symbol"], {"items": [], "ma": None})["items"].append(a)
            for m in ma_hits:
                tt = m["symbol"] if m.get("symbol") in uni_set else m.get("targetedSymbol")
                by_t.setdefault(tt, {"items": [], "ma": None})["ma"] = m
            prog.progress(1.0)
            ranked = sorted(by_t.items(),
                            key=lambda kv: -((3 if kv[1]["ma"] else 0) + len(kv[1]["items"])))
            rows_ = []
            for tt, v in ranked[:10]:
                it = v["items"][0] if v["items"] else None
                if it:
                    head = f"[{it.get('title','')}]({it.get('url','#')})"
                    dt = str(it.get("publishedDate", ""))[:10]
                elif v["ma"]:
                    m = v["ma"]
                    head = f"SEC filing: {m.get('companyName','')} / {m.get('targetedCompanyName','')}"
                    dt = m.get("transactionDate", "")
                else:
                    head, dt = "–", ""
                rows_.append({"Ticker": tt, "Industry": industry_of(tt),
                              "Daily%": pct_fmt(q(tt).get("changePercentage")),
                              "Event": "M&A" if v["ma"] else "order/news",
                              "Headline / filing": head, "Date": dt})
            if rows_:
                st.markdown(pd.DataFrame(rows_).to_markdown(index=False))
            else:
                st.caption("No significant order wins or M&A found in the past month.")
            st.caption("Scans the past 31 days: stock news for the 60 largest names + SEC M&A filings, "
                       "keyword-filtered and ranked by keyword hits (M&A filings weighted 3×).")

        # ---------- 5 · Quality Leader
        else:
            cnt = UNI_LIVE.groupby("industry")["symbol"].count()
            secs = [i2 for i2, c in cnt.items() if i2 != "Other" and c >= 3]
            cand = []
            for ind in secs:
                grp = [s for s in LIVE if industry_of(s) == ind and (q(s).get("marketCap") or 0) > 0]
                grp.sort(key=lambda s: -(q(s)["marketCap"]))
                for rank, s in enumerate(grp[:4], 1):
                    cand.append((s, rank))
            res = []
            for i, (s, rank) in enumerate(cand):
                prog.progress((i + 1) / max(len(cand), 1))
                try:
                    ann = key_metrics_annual(s, 10)
                    ttm = key_metrics_ttm(s)
                except Exception:
                    continue
                if not ttm:
                    continue
                ev, es, nd = ttm.get("evToEBITDATTM"), ttm.get("evToSalesTTM"), ttm.get("netDebtToEBITDATTM")
                if not ev or ev <= 0:
                    continue
                margin = es / ev * 100 if es and es > 0 else None
                pE = None
                if ann and len(ann) >= 5:
                    H = [y.get("evToEBITDA") for y in ann if y.get("evToEBITDA") and y["evToEBITDA"] > 0]
                    if len(H) >= 5:
                        pE = max(0, min(1, (ev - min(H)) / ((max(H) - min(H)) or 1)))
                res.append({"s": s, "rank": rank, "ev": ev, "nd": nd, "margin": margin, "pE": pE})
            by_ind = {}
            for r in res:
                by_ind.setdefault(industry_of(r["s"]), []).append(r)
            for r in res:
                ms = sorted(x["margin"] for x in by_ind[industry_of(r["s"])] if x["margin"] is not None)
                med = ms[len(ms) // 2] if ms else None
                r["cost"] = r["margin"] is not None and med is not None and r["margin"] >= med
                r["score"] = ((1 if r["rank"] == 1 else 0.6 if r["rank"] == 2 else 0.35)
                              + (0.8 if r["cost"] else 0)
                              + (0.6 if (r["nd"] is not None and r["nd"] < 1) else
                                 0.4 if (r["nd"] is not None and r["nd"] < 1.5) else
                                 0 if (r["nd"] is not None and r["nd"] < 2.5) else -0.5 if r["nd"] is not None else 0)
                              + ((1 - r["pE"]) if r["pE"] is not None else 0.3))
                r["pass"] = (r["rank"] <= 2 and r["cost"] and r["nd"] is not None
                             and r["nd"] < 1.5 and r["pE"] is not None and r["pE"] <= 0.4)
            res.sort(key=lambda r: (not r["pass"], -r["score"]))
            np_ = sum(1 for r in res if r["pass"])
            rows_ = [{"Ticker": r["s"], "Name": name_of(r["s"]),
                      "Industry rank": f"{industry_of(r['s'])} #{r['rank']}",
                      "Mkt cap": cap_fmt(q(r["s"]).get("marketCap")),
                      "EBITDA margin %": None if r["margin"] is None else round(r["margin"]),
                      "Cost leader": "✓" if r["cost"] else "",
                      "NetDebt/EBITDA": None if r["nd"] is None else round(r["nd"], 1),
                      "EV/EBITDA": round(r["ev"], 1),
                      "EV pos %": None if r["pE"] is None else round(r["pE"] * 100),
                      "Screen": "pass" if r["pass"] else "near"} for r in res[:10]]
            st.dataframe(pd.DataFrame(rows_), hide_index=True, use_container_width=True)
            st.caption(f"{np_} strict passes. Candidates = top 4 by cap per industry (≥3 live names). "
                       "Pass = top-2 industry leader + EBITDA margin ≥ cohort median + Net Debt/EBITDA "
                       "< 1.5x + EV/EBITDA in bottom 40% of own 10-yr range. "
                       "EBITDA margin derived as EV/Sales ÷ EV/EBITDA.")
        prog.empty()


# ============================================================ ⚙ DIAGNOSTICS
elif section == "⚙ Diagnostics":
    st.subheader("Endpoint diagnostics")
    st.caption("Probes each FMP endpoint the app depends on — useful when a section is blank "
               "(plan limits and rate limits show up here explicitly).")
    if st.button("Run probe"):
        probes = [
            ("company-screener", {"sector": SECTOR, "limit": 1}),
            ("batch-quote", {"symbols": f"{ETF},SPY"}),
            ("quote", {"symbol": "AAPL"}),
            ("historical-price-eod/light", {"symbol": ETF, "from": YTD_FROM}),
            ("historical-price-eod/full", {"symbol": ETF, "from": YTD_FROM}),
            ("key-metrics-ttm", {"symbol": "AAPL"}),
            ("key-metrics", {"symbol": "AAPL", "period": "annual", "limit": 2}),
            ("dividends", {"symbol": "AAPL", "limit": 4}),
            ("news/stock", {"symbols": "AAPL", "limit": 2}),
            ("news/general-latest", {"limit": 2}),
            ("mergers-acquisitions-latest", {"page": 0, "limit": 2}),
            ("batch-commodity-quotes", {}),
        ]
        for path, params in probes:
            try:
                d = fmp_get(path, params, retries=1)
                n = len(d) if isinstance(d, list) else (1 if d else 0)
                st.markdown(f"✅ `{path}` — {n} records")
            except Exception as e:
                st.markdown(f"❌ `{path}` — {e}")
    st.caption(f"Universe: {len(UNI_LIVE)} live names · quotes cached 5 min · history 30 min · "
               "screener/universe 1 h. '🔄 Refresh data' clears all caches.")
