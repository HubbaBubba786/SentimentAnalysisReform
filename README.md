# UK Immigration Sentiment & Reform UK Prominence

## SCC453 Coursework - NLP Research Project

**Research question:** How has the sentiment of UK news media discourse around immigration evolved from the formation of Reform UK (2018) to the present, and how does this correlate with the party's rising prominence?

---

## Quick Start

```bash
# Install dependencies
pip install pandas numpy scipy statsmodels matplotlib seaborn requests pytrends vaderSentiment transformers torch tqdm

# Test everything (no internet needed)
python3 run_all.py --demo

# Full run - collect data + analysis
python3 run_all.py

# Re-run analysis on existing data
python3 run_all.py --skip-collect


## File Structure
SCC453PROJECT/
├── data/
│   ├── external/
│   │   ├── google_trends.csv       ← Reform UK search interest (weekly)
│   │   └── wiki_pageviews.csv      ← Reform UK Wikipedia views (monthly)
│   ├── processed/
│   │   ├── gdelt_processed.csv     ← cleaned + filtered articles
│   │   ├── gdelt_sentiment.csv     ← articles with sentiment scores
│   │   └── weekly_gdelt.csv        ← weekly aggregated time series
│   └── raw/
│       └── gdelt_raw.csv           ← downloaded GDELT articles
├── outputs/
│   ├── figures/
│   │   ├── fig1_main_timeline.png
│   │   ├── fig2_period_comparison.png
│   │   ├── fig3_rolling_correlation.png
│   │   ├── fig4_lag_correlation.png
│   │   ├── fig5_comention_heatmap.png
│   │   └── fig6_sentiment_models.png
│   └── tables/
│       ├── comention_trend.csv
│       ├── correlation.csv
│       ├── lag_correlation.csv
│       ├── mann_whitney.csv
│       └── period_stats.csv
├── run_all.py                       ← main script (run everything)
└── README.md