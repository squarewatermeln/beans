import warnings
import requests
import rasterio
import numpy as np
import time
import pandas as pd
import planetary_computer as pc
import rioxarray  # noqa: F401
import xarray as xr
from datetime import datetime, timedelta, timezone
from pystac_client import Client

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TEST_2021_DATA = False


def _build_time_range(config: dict) -> str:
    if TEST_2021_DATA:
        return "2021-06-15/2021-08-15"
    else:
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=config["lookback_days"])
        return f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"


def fetch_weather(config: dict) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    if TEST_2021_DATA:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": config["latitude"],
            "longitude": config["longitude"],
            "start_date": "2021-06-15",
            "end_date": "2021-08-15",
            "hourly": "temperature_2m,precipitation",
            "timezone": "UTC",
        }
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": config["latitude"],
            "longitude": config["longitude"],
            "past_days": config["lookback_days"],
            "hourly": "temperature_2m,precipitation",
            "timezone": "UTC",
        }

    # THE FIX: 3-Strike Retry Logic with Exponential Backoff
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Bumped timeout to 30 seconds
            resp = requests.get(url, params=params, headers=headers, timeout=30)
            resp.raise_for_status()
            break  # If successful, break out of the retry loop immediately!
        except requests.exceptions.Timeout:
            print(
                f"  [WARN] Open-Meteo timed out (Attempt {attempt + 1}/{max_retries}). Retrying..."
            )
            import time  # Ensure time is available

            time.sleep(2**attempt)  # Sleeps for 1s, then 2s, then 4s...
        except Exception as e:
            print(f"  [ERROR] Open-Meteo API failed with a critical error: {e}")
            return []
    else:
        # This 'else' belongs to the 'for' loop. It only triggers if all 3 retries fail.
        print(
            f"  [ERROR] Open-Meteo completely unresponsive after {max_retries} attempts. Skipping weather."
        )
        return []

    data = resp.json().get("hourly", {})
    if not data:
        return []

    records = []
    for t, temp, precip in zip(
        data.get("time", []),
        data.get("temperature_2m", []),
        data.get("precipitation", []),
    ):
        records.append(
            {
                "Commodity": config["commodity_name"],
                "Datetime": t.replace("T", " "),
                "Source": "Weather",
                "Temperature_C": temp,
                "Precipitation_mm": precip,
            }
        )
    return records


def generate_grid_chunks(bbox: list, chunk_size=0.3) -> list[list]:
    min_lon, min_lat, max_lon, max_lat = bbox
    width = max_lon - min_lon
    height = max_lat - min_lat

    if width <= chunk_size * 1.2 and height <= chunk_size * 1.2:
        return [bbox]

    lon_steps = max(1, int(np.ceil(width / chunk_size)))
    lat_steps = max(1, int(np.ceil(height / chunk_size)))
    lon_step_size = width / lon_steps
    lat_step_size = height / lat_steps

    grid = []
    for i in range(lon_steps):
        for j in range(lat_steps):
            grid.append(
                [
                    min_lon + (i * lon_step_size),
                    min_lat + (j * lat_step_size),
                    min_lon + ((i + 1) * lon_step_size),
                    min_lat + ((j + 1) * lat_step_size),
                ]
            )
    return grid


def load_band(item, band_key: str, sub_bbox: list) -> xr.DataArray:
    href = item.assets[band_key].href
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="tif,tiff",
        VSI_CACHE=True,
    )
    with env:
        with rioxarray.open_rasterio(href, overview_level=2) as da:
            da_clipped = da.rio.clip_box(*sub_bbox, crs="EPSG:4326")
            da_loaded = da_clipped.squeeze("band", drop=True).astype(np.float32).load()
    return da_loaded


def fetch_satellite(config: dict) -> list[dict]:
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)
    time_range = _build_time_range(config)
    main_bbox = config["bbox"]

    # 1. Split up the map first
    grid_bboxes = generate_grid_chunks(main_bbox)
    print(f"  [INFO] Processing MapReduce: {len(grid_bboxes)} spatial chunks...")

    # A dictionary to hold the day-by-day arrays
    daily_aggregates = {}

    # 2. Request data for ONE section at a time
    for idx, s_box in enumerate(grid_bboxes):
        print(f"    -> [CHUNK {idx+1}/{len(grid_bboxes)}] Fetching and computing...")

        # Search ONLY this specific chunk
        search_opt = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=s_box,
            datetime=time_range,
            query={"eo:cloud_cover": {"lt": 20}},
        )
        for item in list(search_opt.items()):
            date_key = item.datetime.strftime("%Y-%m-%d %H:%M")
            if date_key not in daily_aggregates:
                daily_aggregates[date_key] = {
                    "ndvis": [],
                    "pssrs": [],
                    "vh_vvs": [],
                    "opt_src": "Optical (S2)",
                    "rad_src": "Radar (S1)",
                }

            try:
                signed = pc.sign(item)
                red = load_band(signed, "B04", s_box)
                nir = load_band(signed, "B08", s_box)
                nir = nir.rio.reproject_match(red)
                valid = (red > 0) & (nir > 0)
                red_v, nir_v = red.where(valid), nir.where(valid)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    # --- THE FARMLAND FILTER ---
                    # Calculate raw NDVI and PSSR arrays
                    ndvi_array = (nir_v - red_v) / (nir_v + red_v)
                    pssr_array = nir_v / red_v

                    # Flatten and filter out non-farmland (NDVI < 0.2)
                    # This removes houses, roads, and bare dirt from the calculation
                    ndvi_values = ndvi_array.values.flatten()
                    pssr_values = pssr_array.values.flatten()

                    mask = (ndvi_values > 0.2) & (~np.isnan(ndvi_values))
                    filtered_ndvi = ndvi_values[mask]
                    filtered_pssr = pssr_values[mask]

                    if filtered_ndvi.size > 0:
                        daily_aggregates[date_key]["ndvis"].append(
                            float(np.nanmean(filtered_ndvi))
                        )
                        daily_aggregates[date_key]["pssrs"].append(
                            float(np.nanmean(filtered_pssr))
                        )
                    # ---------------------------

            except Exception as e:
                # print(f"      [DEBUG] Optical skip: {e}")
                pass

        search_sar = catalog.search(
            collections=["sentinel-1-rtc"], bbox=s_box, datetime=time_range
        )
        for item in list(search_sar.items()):
            date_key = item.datetime.strftime("%Y-%m-%d %H:%M")
            if date_key not in daily_aggregates:
                daily_aggregates[date_key] = {
                    "ndvis": [],
                    "pssrs": [],
                    "vh_vvs": [],
                    "opt_src": "Optical (S2)",
                    "rad_src": "Radar (S1)",
                }

            try:
                signed = pc.sign(item)
                vv = load_band(signed, "vv", s_box)
                vh = load_band(signed, "vh", s_box)
                vh = vh.rio.reproject_match(vv)
                valid = (vv > 0) & (vh > 0)
                vv_v, vh_v = vv.where(valid), vh.where(valid)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    # Radar doesn't need an NDVI filter as it measures structure
                    # We store the average of valid radar pixels for this chunk
                    daily_aggregates[date_key]["vh_vvs"].append(
                        float(np.nanmean((vh_v / vv_v).values))
                    )
            except Exception:
                pass

    # 4. Average all the text data day by day and build the final list
    records = []
    for date_key, vals in daily_aggregates.items():
        if vals["ndvis"] and vals["pssrs"]:
            records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": date_key,
                    "Source": vals["opt_src"],
                    "NDVI": round(np.nanmean(vals["ndvis"]), 4),
                    "PSSR": round(np.nanmean(vals["pssrs"]), 4),
                }
            )
        if vals["vh_vvs"]:
            records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": date_key,
                    "Source": vals["rad_src"],
                    "VH_VV_Ratio": round(np.nanmean(vals["vh_vvs"]), 4),
                }
            )

    return records
