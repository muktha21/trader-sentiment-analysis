# Trader Sentiment Analysis – Muktha

An end-to-end **Data & Business Analytics** project examining how Hyperliquid trader activity, position sizing, execution style, and profitability vary across **Bitcoin Fear & Greed Index** market regimes (`2023-05-01` to `2025-05-01`).

Includes a fully reproducible analytical pipeline ([src/analysis.py](src/analysis.py)), an executable Jupyter notebook ([Trader_Sentiment_Analysis_Muktha.ipynb](Trader_Sentiment_Analysis_Muktha.ipynb)), and an interactive **Streamlit + Plotly** dashboard ([app.py](app.py)).

---

## Dataset Overview & Alignment Fix

1. **Hyperliquid Historical Trader Data** ([Google Drive](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view))
   - **211,224** fills across **32** accounts and **246** coins (`Size USD`, `Execution Price`, `Direction`, `Closed PnL`, `Fee`, `Crossed`, `Order ID`, `Timestamp IST`).
2. **Bitcoin Fear & Greed Index** ([Google Drive](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view))
   - Daily sentiment index (`0–100` score and 5 classifications: `Extreme Fear`, `Fear`, `Neutral`, `Greed`, `Extreme Greed`).

> **Timestamp Alignment Fix:** The raw `Timestamp` column in the CSV was rounded to 3-digit scientific notation (`1.73E+12`), and naive `pd.to_datetime()` parsing previously collapsed dates to `1970-01-01`. Parsing the exact minute-level `Timestamp IST` (`%d-%m-%Y %H:%M`) and converting `UTC+05:30 -> UTC` matches **100% (211,224 / 211,224)** of trades to the daily Fear & Greed Index without simulation.

---

## Key Analytical Findings

| Sentiment Regime | Active Days | Volume / Day ($M) | Median Trade Size | Taker Rate | Long/Short Open Ratio | Closing Win Rate | Profit Factor | PnL Efficiency (bps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Extreme Fear** | 14 | $8.32M | $789.07 | 59.47% | 1.88x | 77.65% | 2.81 | 89.89 |
| **Fear** | 89 | $5.46M | $699.26 | 59.83% | 1.48x | 84.95% | 5.36 | 57.10 |
| **Neutral** | 64 | $3.00M | $556.81 | 59.50% | 1.91x | 79.63% | 4.77 | 65.71 |
| **Greed** | 197 | $1.37M | $555.00 | 62.22% | 0.71x | 77.84% | 3.16 | 88.32 |
| **Extreme Greed** | 112 | $1.14M | $500.20 | 62.50% | 0.89x | 88.51% | 10.14 | 203.47 |

* **Fear Drives 5–7x Higher Daily Volume:** Once normalized by active days, `Extreme Fear` ($8.32M/day) and `Fear` ($5.46M/day) generate dramatically higher daily turnover and larger median trade sizes than `Greed` ($1.37M/day) and `Extreme Greed` ($1.14M/day) (Kruskal–Wallis *p* < 0.0001).
* **Contrarian Positioning:** `Open Long / Open Short` ratios are **1.88x** in `Extreme Fear` and **1.48x** in `Fear`, flipping to **0.71x** in `Greed` and **0.89x** in `Extreme Greed`.
* **Highest Capital Efficiency in Extreme Greed:** `Extreme Greed` achieves an **88.51%** closing win rate, **10.14** profit factor, and **203.47 bps** PnL efficiency ($2.59M net PnL on $127.16M volume).
* **Whale vs. Retail Divergence & Pareto Concentration:** The top 3 accounts represent **55.36%** of total volume. Top-20% Whale accounts execute **66.6% more fills** on the `Fear-Side` (`51,724` vs. `31,048`), while Bottom-50% Retail accounts execute **2.44x more fills** on the `Greed-Side` (`26,803` vs. `10,963`).
* **Higher Taker Aggression in Greed:** Spread-crossing (`Crossed == True`) rises from **59.47%** in `Extreme Fear` to **62.50%** in `Extreme Greed`.

---

## Project Structure

```text
├── app.py                                   # Interactive Streamlit + Plotly analytics dashboard
├── src/
│   └── analysis.py                          # Data ingestion, UTC alignment, feature engineering & stats
├── Trader_Sentiment_Analysis_Muktha.ipynb   # Full exploratory, behavioral & statistical notebook
├── requirements.txt                         # Python dependencies
├── .gitignore
└── README.md
```

---

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the interactive Streamlit dashboard** (datasets auto-download to `data/` on first run if absent):
   ```bash
   streamlit run app.py
   ```
3. **Or run the Jupyter notebook:**
   ```bash
   jupyter notebook Trader_Sentiment_Analysis_Muktha.ipynb
   ```

---

## Author

**Muktha**  
Data & Business Analytics Portfolio Project — Behavioral Finance & Crypto Derivatives
