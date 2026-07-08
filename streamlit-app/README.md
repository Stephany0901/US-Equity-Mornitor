# US Equity Sector Monitor (Streamlit)

Sector-picker version of the Oil & Gas Equity Monitor. Pick one of 11 FMP sectors and a universe size; the app builds the universe live from the FMP stock screener (actively-trading US common stocks, ETFs/funds excluded) and serves:

- **1 · Price Filter** — daily/weekly/YTD returns, YTD vs sector SPDR and SPY, 52-week position, MA distance
- **2 · Peer Comparison** — EV/EBITDA, FCF yield, Net Debt/EBITDA, ROE vs same-industry, similar-cap peers
- **3 · Historical Valuation** — TTM spot vs own 5-year range
- **4 · Technical Analysis** — candles, SMA/EMA, RSI, MACD, OBV, trend channel, pivot S/R, indicator read
- **5 · vs Sector/Market** — correlation and price ratios vs sector ETF and SPY (crack spread for Energy)
- **6 · News Monitor** — sector-relevant market headlines + per-stock news
- **7 · Sector Performance** — sector complex + all 11 SPDRs, daily/weekly/YTD
- **★ Screeners** — Momentum, High Dividend, Value, Event-Driven, Quality Leader
- **⚙ Diagnostics** — probes every FMP endpoint the app uses

Data: [Financial Modeling Prep](https://financialmodelingprep.com) stable API.

## Run locally

```bash
pip install -r requirements.txt
export FMP_API_KEY=your_key_here        # or use .streamlit/secrets.toml
streamlit run app.py
```

Or create `.streamlit/secrets.toml` (never commit this file):

```toml
FMP_API_KEY = "your_key_here"
```

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repo (files at repo root, or keep the `streamlit-app/` subfolder):
   ```bash
   git init
   git add app.py requirements.txt README.md .gitignore .streamlit/config.toml
   git commit -m "US Equity Sector Monitor"
   git remote add origin https://github.com/<you>/us-equity-sector-monitor.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo/branch, main file `app.py` (or `streamlit-app/app.py` if you kept the subfolder).
3. In the app's **Settings → Secrets**, add:
   ```toml
   FMP_API_KEY = "your_key_here"
   ```
4. Deploy. Use **⚙ Diagnostics** inside the app to verify every endpoint works on your FMP plan.

## Notes

- **Rate limits**: the app retries HTTP 429 with backoff and never caches failed loads — if a section is blank, wait a minute and hit "🔄 Refresh data". Weekly/YTD returns need one history call per name, so prefer Top 100–300 universes on the FMP Starter plan.
- **Stale names**: tickers whose last FMP quote is >20 days old are pruned as delisted; tickers that return no quote on a load are listed in a warning expander (not pruned) so nothing silently disappears.
- Universe/screener data cached 1 h, quotes 5 min, history 30 min.
