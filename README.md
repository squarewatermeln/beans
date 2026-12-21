# Beans

A commodity trading engine that reads crop health from space.

Every day, Beans pulls fresh satellite imagery for five growing regions, works out how the crops are doing, combines that with the weather and the forecast, and decides whether a crop failure or a bumper harvest is coming. If it sees one, it trades the companies that a shock like that would hit: shippers, railways, processors, fertiliser makers and substitutes.

| Region | Crop |
| --- | --- |
| Brazil (Minas Gerais) | Coffee |
| Ivory Coast | Cocoa |
| US Midwest | Corn |
| Black Sea | Wheat |
| South East Asia | Palm oil |

## How it works

1. **Satellite data.** Queries Microsoft's Planetary Computer STAC API for Sentinel-2 L2A imagery (under 20% cloud cover), splits each region into a grid, and computes NDVI from the red (B04) and near-infrared (B08) bands. It also collects Sentinel-1 radar for the same areas, since radar sees through cloud. Results are stored in Postgres, with a five-year backfill for a baseline.
2. **Weather.** Pulls recent observations and the forecast from Open-Meteo, checking for frost and drought against per-crop thresholds.
3. **Signal.** Compares current NDVI with its history as a z-score and tracks how fast it is changing. Crop stress plus frost or drought gives a crop-failure scenario. An early-warning version fires on a sharp drop in crop health, and a forecast version front-runs weather that hasn't arrived yet. Strong crops in good weather give a bumper-harvest scenario.
4. **Trades.** Each region's config holds a causal matrix: for each scenario, the listed companies across Nasdaq, NYSE, LSE, TSX and B3 and the reasoning for going long or short on each. Orders go through Alpaca, skipping tickers it already holds. Each signal is annotated with FX exposure, whether the move has already happened (alpha decay) and options implied volatility.
5. **Reporting.** Logs every decision for audit and sends a daily portfolio summary to Telegram.

## Running it

It runs once a day on GitHub Actions (`.github/workflows/daily_trader.yml`). To run it locally:

```bash
pip install -r requirements.txt
export ALPACA_KEY=... ALPACA_SECRET=... DATABASE_URL=... TELEGRAM_TOKEN=... TELEGRAM_CHAT_ID=...
python main.py
```

To add a region, add a JSON file to `configs/` with a bounding box, weather thresholds and a causal matrix.

## Stack

Python, pystac-client, Planetary Computer, rasterio, rioxarray, xarray, pandas, NumPy, SQLAlchemy and Postgres, Alpaca, yfinance, Open-Meteo, GitHub Actions.

Not financial advice.
