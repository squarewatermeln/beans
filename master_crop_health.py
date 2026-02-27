"""
Master Crop Health Data Pipeline (Cloud Edition)
=======================================================================
Extracts optical vegetation indices, structural radar backscatter,
and hyper-local weather telemetry.

Includes a toggle to switch between Live Data and the 2021 Disaster Backtest.
Pushes data directly to a Supabase PostgreSQL database.
"""

from __future__ import annotations

import os
import warnings
import requests
from datetime import datetime, timedelta, timezone

import rasterio
import numpy as np
import pandas as pd
import planetary_computer as pc
import rioxarray  # noqa: F401
import xarray as xr
from pystac_client import Client
from sqlalchemy import create_engine

# ---------------------------------------------------------------------------
# Configuration & Simulation Toggle
# ---------------------------------------------------------------------------
# Set to True to pull the July 2021 Disaster data. Set to False for Live Trading.
TEST_2021_DATA = True

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Bounding box & Coordinates for Patrocínio, Minas Gerais, Brazil
BBOX = [-47.1, -19.0, -46.8, -18.7]
LATITUDE = -18.94
LONGITUDE = -46.99
LOOKBACK_DAYS = 60

# Optical (Sentinel-2) Config
OPTICAL_COLLECTION = "sentinel-2-l2a"
MAX_CLOUD_COVER = 20  # percent
BAND_RED = "B04"
BAND_NIR = "B08"

# Radar (Sentinel-1 SAR) Config
SAR_COLLECTION = "sentinel-1-rtc"
BAND_VV = "vv"
BAND_VH = "vh"

# ---------------------------------------------------------------------------
# Core Functions
# ---------------------------------------------------------------------------


def _build_time_range() -> str:
    """Returns the time range string based on the active mode."""
    if TEST_2021_DATA:
        return "2021-06-15/2021-08-15"
    else:
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=LOOKBACK_DAYS)
        return f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"


def fetch_weather_telemetry() -> list[dict]:
    """Fetches weather data, routing to Archive or Forecast API based on mode."""
    if TEST_2021_DATA:
        print(
            "\n[INFO] MODE: BACKTEST. Fetching historical archive weather for Summer 2021..."
        )
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": "2021-06-15",
            "end_date": "2021-08-15",
            "hourly": "temperature_2m,precipitation",
            "timezone": "UTC",
        }
    else:
        print(
            f"\n[INFO] MODE: LIVE. Fetching hourly weather telemetry for the last {LOOKBACK_DAYS} days..."
        )
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "past_days": LOOKBACK_DAYS,
            "hourly": "temperature_2m,precipitation",
            "timezone": "UTC",
        }

    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    weather_records = []
    for t, temp, precip in zip(
        data["time"], data["temperature_2m"], data["precipitation"]
    ):
        formatted_time = t.replace("T", " ")
        weather_records.append(
            {
                "Datetime": formatted_time,
                "Source": "Weather",
                "Temperature_C": temp,
                "Precipitation_mm": precip,
            }
        )

    print(f"[INFO] Found {len(weather_records)} hourly weather records.")
    return weather_records


def query_optical_items(catalog: Client) -> list:
    search = catalog.search(
        collections=[OPTICAL_COLLECTION],
        bbox=BBOX,
        datetime=_build_time_range(),
        query={"eo:cloud_cover": {"lt": MAX_CLOUD_COVER}},
    )
    items = list(search.items())
    print(f"[INFO] Found {len(items)} Optical (Sentinel-2) scenes.")
    return items


def query_sar_items(catalog: Client) -> list:
    search = catalog.search(
        collections=[SAR_COLLECTION],
        bbox=BBOX,
        datetime=_build_time_range(),
    )
    items = list(search.items())
    print(f"[INFO] Found {len(items)} Radar (Sentinel-1) scenes.")
    return items


def load_band(item, band_key: str) -> xr.DataArray:
    href = item.assets[band_key].href
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="tif,tiff",
        VSI_CACHE=True,
    )
    with env:
        with rioxarray.open_rasterio(href, overview_level=2) as da:
            da_clipped = da.rio.clip_box(*BBOX, crs="EPSG:4326")
            da_loaded = da_clipped.squeeze("band", drop=True).astype(np.float32).load()
    return da_loaded


def compute_optical_indices(
    red: xr.DataArray, nir: xr.DataArray
) -> tuple[float, float]:
    valid = (red > 0) & (nir > 0)
    red_v = red.where(valid)
    nir_v = nir.where(valid)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ndvi = (nir_v - red_v) / (nir_v + red_v)
        pssr = nir_v / red_v

    return float(np.nanmean(ndvi.values)), float(np.nanmean(pssr.values))


def compute_sar_indices(
    vv: xr.DataArray, vh: xr.DataArray
) -> tuple[float, float, float]:
    valid = (vv > 0) & (vh > 0)
    vv_v = vv.where(valid)
    vh_v = vh.where(valid)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        vh_vv_ratio = vh_v / vv_v

    return (
        float(np.nanmean(vv_v.values)),
        float(np.nanmean(vh_v.values)),
        float(np.nanmean(vh_vv_ratio.values)),
    )


def main() -> pd.DataFrame:
    records: list[dict] = []

    # 1. Fetch Weather Data
    weather_records = fetch_weather_telemetry()
    records.extend(weather_records)

    # 2. Fetch Satellite Data
    print("\n[INFO] Connecting to Planetary Computer for Satellite imagery...")
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)

    optical_items = query_optical_items(catalog)
    sar_items = query_sar_items(catalog)

    # 3. Process Optical Data
    for item in optical_items:
        scene_date = item.datetime.strftime("%Y-%m-%d %H:%M")
        print(f"  [OPTICAL] Processing {item.id}  ({scene_date}) ...")
        try:
            signed_item = pc.sign(item)
            red = load_band(signed_item, BAND_RED)
            nir = load_band(signed_item, BAND_NIR)
            nir = nir.rio.reproject_match(red)

            avg_ndvi, avg_pssr = compute_optical_indices(red, nir)
            records.append(
                {
                    "Datetime": scene_date,
                    "Source": "Optical (S2)",
                    "NDVI": round(avg_ndvi, 4),
                    "PSSR": round(avg_pssr, 4),
                }
            )
        except Exception as exc:
            print(f"  [WARN] Skipping {item.id}: {exc}")

    # 4. Process Radar Data
    for item in sar_items:
        scene_date = item.datetime.strftime("%Y-%m-%d %H:%M")
        print(f"  [RADAR] Processing {item.id}  ({scene_date}) ...")
        try:
            signed_item = pc.sign(item)
            vv = load_band(signed_item, BAND_VV)
            vh = load_band(signed_item, BAND_VH)
            vh = vh.rio.reproject_match(vv)

            mean_vv, mean_vh, vh_vv_ratio = compute_sar_indices(vv, vh)
            records.append(
                {
                    "Datetime": scene_date,
                    "Source": "Radar (S1)",
                    "Mean_VV": round(mean_vv, 4),
                    "Mean_VH": round(mean_vh, 4),
                    "VH_VV_Ratio": round(vh_vv_ratio, 4),
                }
            )
        except Exception as exc:
            print(f"  [WARN] Skipping {item.id}: {exc}")

    if not records:
        print("[WARN] No data was collected.")
        return pd.DataFrame()

    # 5. Create DataFrame, sort chronologically
    df = pd.DataFrame(records)

    cols = [
        "Datetime",
        "Source",
        "Temperature_C",
        "Precipitation_mm",
        "NDVI",
        "PSSR",
        "Mean_VV",
        "Mean_VH",
        "VH_VV_Ratio",
    ]
    df = df.reindex(columns=cols).sort_values("Datetime").reset_index(drop=True)

    # 6. Push to Supabase
    db_url = os.environ.get("DATABASE_URL")
    mode_text = "BACKTEST (2021)" if TEST_2021_DATA else "LIVE"

    if not db_url:
        print(
            "[ERROR] DATABASE_URL environment variable not set! Cannot save to cloud."
        )
    else:
        try:
            print("\n[INFO] Establishing secure connection to Supabase...")
            engine = create_engine(db_url)
            # 'replace' drops the old table and inserts the new 60-day batch
            df.to_sql("crop_health", engine, if_exists="replace", index=False)
            print(
                f"[INFO] Sensor Fusion complete. {mode_text} results synced to Cloud Database table 'crop_health'."
            )
        except Exception as e:
            print(f"[ERROR] Failed to push to database: {e}")

    return df


if __name__ == "__main__":
    main()
