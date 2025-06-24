# Trader Sentiment Analysis – Mukthaa

This project explores how trader behavior varies under different Bitcoin market sentiments (Fear vs. Greed). The analysis is based on historical trader data provided by Hyperliquid.

Note: Since the provided sentiment data and trader data did not align date-wise, simulated sentiment values were used for exploratory purposes.

---

## Dataset Overview

### Trader Data
- Contains information like timestamp, trade size, side (long/short), execution price, and PnL.
- Source: [Hyperliquid Data](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view)

### Sentiment Data (Simulated)
- Original sentiment (Fear/Greed) was simulated using `np.random.choice()` due to no direct date mapping.
- Original link: [Fear-Greed Index](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view)

---

## Analysis Highlights

1. **Number of Trades by Market Sentiment**  
   Shows how trade volume differs between fear and greed market conditions.

2. **Average Trade Size by Sentiment**  
   Compares trade size (in USD) under fear vs. greed sentiment.

---

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Google Colab

---

## Key Insight

Although sentiment was simulated, the structure allows for easy replacement with real aligned sentiment data. The same logic can help build strategies that adapt based on emotional market shifts.

---

## Author

**Mukthaa**  
Aspiring Data Scientist passionate about combining behavioral finance and quantitative trading.

---

## Contact

If you have any questions or feedback, feel free to reach out via LinkedIn or GitHub.
