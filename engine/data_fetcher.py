import warnings
import requests
import rasterio
import numpy as np
import time
import os
import uuid
import pandas as pd
import planetary_computer as pc
import rioxarray  # noqa: F401
import xarray as xr
from datetime import datetime, timedelta, timezone
from pystac_client import Client
import pystac_client  # Added to catch specific API errors
from sqlalchemy import create_engine, pool, text

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TEST_2021_DATA = False


# --- UPGRADE: Stateful Database Memory ---
def get_db_engine():
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        return None
    return create_engine(db_url, poolclass=pool.NullPool)


def get_last_processed_date(commodity_name):
    """Finds the last date we successfully processed this commodity."""
    engine = get_db_engine()
    if not engine:
        return None
    try:
        query = f"""
            SELECT MAX("Datetime") as last_date 
            FROM public.crop_health 
            WHERE "Commodity" = '{commodity_name}'
        """
        df = pd.read_sql(query, engine)
        if not df.empty and pd.notna(df["last_date"].iloc[0]):
            return pd.to_datetime(df["last_date"].iloc[0]).replace(tzinfo=timezone.utc)
    except Exception as e:
        print(f"  [DB WARN] Could not fetch last date: {e}")
    return None


def write_to_db(records):
    """Writes the new daily MapReduce chunks directly to the database with Deduplication."""
    if not records:
        return
    engine = get_db_engine()
    if not engine:
        return
    try:
        df = pd.DataFrame(records)
        commodity = df["Commodity"].iloc[0]

        # --- THE FIX: Deduplication Filter ---
        # Fetch existing dates from the database to prevent overlap duplication
        query = f"""SELECT "Datetime", "Source" FROM public.crop_health WHERE "Commodity" = '{commodity}'"""
        try:
            existing_df = pd.read_sql(query, engine)
            if not existing_df.empty:
                # Create a composite key (Datetime + Source) to compare
                df["dedup_key"] = df["Datetime"] + "_" + df["Source"]
                existing_df["dedup_key"] = (
                    existing_df["Datetime"] + "_" + existing_df["Source"]
                )

                # Keep only the rows that DO NOT already exist in the database
                df = df[~df["dedup_key"].isin(existing_df["dedup_key"])].copy()
                df = df.drop(columns=["dedup_key"])
        except Exception as e:
            print(f"  [DB WARN] Deduplication check skipped: {e}")

        # If everything was a duplicate, stop here and don't write anything
        if df.empty:
            print("  [DB INFO] Delta fetch complete. No truly new records to append.")
            return
        # -------------------------------------

        # Generate primary keys only for the genuinely new records
        df["Record_ID"] = [str(uuid.uuid4()) for _ in range(len(df))]

        # Ensure correct column names matching your Supabase table
        cols = [
            "Record_ID",
            "Commodity",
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
        for col in cols:
            if col not in df.columns:
                df[col] = np.nan

        df = df[cols]
        df.to_sql("crop_health", engine, if_exists="append", index=False)
        print(f"  [DB INFO] Successfully appended {len(df)} new rows to crop_health.")
    except Exception as e:
        print(f"  [DB ERROR] Failed to write to DB: {e}")


def get_full_history(commodity_name, lookback_days):
    """Fetches the complete history from the DB for the signal processor."""
    engine = get_db_engine()
    if not engine:
        return pd.DataFrame()

    # We fetch back 5 years so the signal processor can do the True Z-Score math
    end_date = datetime.now(tz=timezone.utc)
    start_date = end_date - timedelta(days=(365 * 5) + 30)
    start_str = start_date.strftime("%Y-%m-%d")

    try:
        query = f"""
            SELECT * FROM public.crop_health 
            WHERE "Commodity" = '{commodity_name}' 
            AND "Datetime" >= '{start_str}'
            ORDER BY "Datetime" ASC
        """
        df = pd.read_sql(query, engine)
        return df
    except Exception as e:
        print(f"  [DB ERROR] Failed to load history: {e}")
        return pd.DataFrame()


# ----------------------------------------


def _build_time_range(config: dict, last_date=None) -> str:
    end = datetime.now(tz=timezone.utc)

    if TEST_2021_DATA:
        return "2021-06-15/2021-08-15"

    # --- UPGRADE: The Delta Fetch ---
    if last_date:
        start = last_date - timedelta(days=1)
        print(
            f"  [INFO] DB found. Fetching DELTA from {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}"
        )
    else:
        start = end - timedelta(days=config["lookback_days"])
        print(f"  [INFO] No DB history. Fetching FULL 60-day history.")

    return f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"


def fetch_weather(config: dict) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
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

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=30)
            resp.raise_for_status()
            break
        except requests.exceptions.Timeout:
            print(
                f"  [WARN] Open-Meteo timed out (Attempt {attempt + 1}/{max_retries}). Retrying..."
            )
            time.sleep(2**attempt)
        except Exception as e:
            print(f"  [ERROR] Open-Meteo API failed: {e}")
            return []
    else:
        print(f"  [ERROR] Open-Meteo unresponsive. Skipping.")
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


# INCREASED CHUNK SIZE to 0.5 to massive speed up processing
def generate_grid_chunks(bbox: list, chunk_size=0.5) -> list[list]:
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


# --- UPGRADE: The 5-Year Time Machine ---
def backfill_5yr_history(config: dict, current_date: datetime):
    """Fetches the exact 30-day calendar window for the past 5 years."""
    engine = get_db_engine()
    if not engine:
        return

    month = current_date.month
    commodity = config["commodity_name"]

    # THE FIX: Cast the text column to a TIMESTAMP so PostgreSQL can extract the month
    query = f"""
        SELECT COUNT(*) as cnt FROM public.crop_health 
        WHERE "Commodity" = '{commodity}' 
        AND EXTRACT(MONTH FROM CAST("Datetime" AS TIMESTAMP)) = {month}
        AND EXTRACT(YEAR FROM CAST("Datetime" AS TIMESTAMP)) < {current_date.year}
    """
    try:
        df_check = pd.read_sql(query, engine)
        if df_check["cnt"].iloc[0] > 10:  # We already have historical data!
            print(
                f"  [TIME MACHINE] 5-Year baseline for Month {month} already exists in DB. Skipping backfill."
            )
            return
    except Exception as e:
        print(f"  [DB ERROR] Time Machine check failed: {e}")
        pass  # If the check fails, we proceed to backfill just in case

    print(
        f"  [TIME MACHINE] Missing 5-Year historical baseline for Month {month}. Backfilling now..."
    )
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)
    grid_bboxes = generate_grid_chunks(config["bbox"])

    historical_records = []

    # Loop through the past 5 years
    for back_year in range(1, 6):
        target_year = current_date.year - back_year
        # Create a 30 day window around today's date in the historical year
        start = datetime(target_year, current_date.month, 1, tzinfo=timezone.utc)

        # Safely handle end of month
        if current_date.month == 12:
            end = datetime(target_year + 1, 1, 1, tzinfo=timezone.utc) - timedelta(
                days=1
            )
        else:
            end = datetime(
                target_year, current_date.month + 1, 1, tzinfo=timezone.utc
            ) - timedelta(days=1)

        time_range = f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"
        print(f"    -> Fetching baseline for {target_year} ({time_range})...")

        daily_aggregates = {}
        total_chunks = len(grid_bboxes)

        for chunk_idx, s_box in enumerate(grid_bboxes):
            print(
                f"      -> [TIME MACHINE {target_year}] Crunching chunk {chunk_idx + 1}/{total_chunks}..."
            )

            # NOTE: If timeouts happen here too, we can add the same retry wrapper here!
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
                        "opt_src": "Optical (S2)",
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
                        ndvi_array = (nir_v - red_v) / (nir_v + red_v)
                        pssr_array = nir_v / red_v
                        mask = ndvi_array.values.flatten() > 0.2
                        if mask.any():
                            daily_aggregates[date_key]["ndvis"].append(
                                float(np.nanmean(ndvi_array.values.flatten()[mask]))
                            )
                            daily_aggregates[date_key]["pssrs"].append(
                                float(np.nanmean(pssr_array.values.flatten()[mask]))
                            )
                except Exception:
                    pass
            time.sleep(2)  # Be polite to Microsoft

        for date_key, vals in daily_aggregates.items():
            if vals["ndvis"] and vals["pssrs"]:
                historical_records.append(
                    {
                        "Commodity": commodity,
                        "Datetime": date_key,
                        "Source": vals["opt_src"],
                        "NDVI": round(np.nanmean(vals["ndvis"]), 4),
                        "PSSR": round(np.nanmean(vals["pssrs"]), 4),
                    }
                )

    if historical_records:
        write_to_db(historical_records)
        print("  [TIME MACHINE] 5-Year baseline successfully written to memory.")


def fetch_satellite(config: dict) -> list[dict]:
    # 1. Ask the Database for the last date we processed
    last_processed_date = get_last_processed_date(config["commodity_name"])

    # --- Trigger the Time Machine if needed ---
    backfill_5yr_history(config, datetime.now(tz=timezone.utc))

    # 2. Build the time range (Only fetch what we are missing)
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)
    time_range = _build_time_range(config, last_processed_date)
    main_bbox = config["bbox"]

    grid_bboxes = generate_grid_chunks(main_bbox)
    print(f"  [INFO] Processing MapReduce: {len(grid_bboxes)} chunks...")

    daily_aggregates = {}
    max_stac_retries = 3

    for idx, s_box in enumerate(grid_bboxes):
        print(f"    -> [CHUNK {idx+1}/{len(grid_bboxes)}] Fetching Delta...")

        # --- RETRY WRAPPER: OPTICAL DATA ---
        opt_items = []
        for attempt in range(max_stac_retries):
            try:
                search_opt = catalog.search(
                    collections=["sentinel-2-l2a"],
                    bbox=s_box,
                    datetime=time_range,
                    query={"eo:cloud_cover": {"lt": 20}},
                )
                opt_items = list(search_opt.items())
                break  # Break out of loop on success
            except pystac_client.exceptions.APIError as e:
                if attempt < max_stac_retries - 1:
                    wait_time = 2 ** (attempt + 1)
                    print(
                        f"      [WARN] STAC Optical Timeout on Chunk {idx+1}. Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    print(
                        f"      [ERROR] STAC Optical API failed after {max_stac_retries} attempts. Skipping chunk."
                    )
            except Exception as e:
                print(f"      [ERROR] Unexpected error during STAC Optical query: {e}")
                break

        for item in opt_items:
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
                    ndvi_array = (nir_v - red_v) / (nir_v + red_v)
                    pssr_array = nir_v / red_v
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
            except Exception:
                pass

        # --- RETRY WRAPPER: RADAR DATA ---
        sar_items = []
        for attempt in range(max_stac_retries):
            try:
                search_sar = catalog.search(
                    collections=["sentinel-1-rtc"], bbox=s_box, datetime=time_range
                )
                sar_items = list(search_sar.items())
                break  # Break out of loop on success
            except pystac_client.exceptions.APIError as e:
                if attempt < max_stac_retries - 1:
                    wait_time = 2 ** (attempt + 1)
                    print(
                        f"      [WARN] STAC SAR Timeout on Chunk {idx+1}. Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    print(
                        f"      [ERROR] STAC SAR API failed after {max_stac_retries} attempts. Skipping chunk."
                    )
            except Exception as e:
                print(f"      [ERROR] Unexpected error during STAC SAR query: {e}")
                break

        for item in sar_items:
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
                    daily_aggregates[date_key]["vh_vvs"].append(
                        float(np.nanmean((vh_v / vv_v).values))
                    )
            except Exception:
                pass

        # To avoid being blocked by Microsoft when doing big blocks, sleep shortly
        if opt_items or sar_items:
            time.sleep(2)

    # 3. Format the NEW data we just downloaded
    new_records = []
    for date_key, vals in daily_aggregates.items():
        if vals["ndvis"] and vals["pssrs"]:
            new_records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": date_key,
                    "Source": vals["opt_src"],
                    "NDVI": round(np.nanmean(vals["ndvis"]), 4),
                    "PSSR": round(np.nanmean(vals["pssrs"]), 4),
                }
            )
        if vals["vh_vvs"]:
            new_records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": date_key,
                    "Source": vals["rad_src"],
                    "VH_VV_Ratio": round(np.nanmean(vals["vh_vvs"]), 4),
                }
            )

    # 4. Write the new delta data to the database
    if new_records:
        write_to_db(new_records)
    else:
        print("  [INFO] No new satellite data found for this delta period.")

    # 5. Fetch the entire history from the DB so the signal processor has the full picture
    db_history_df = get_full_history(config["commodity_name"], config["lookback_days"])

    if not db_history_df.empty:
        # Convert DB history to list of dicts to match the expected format
        full_records = db_history_df.to_dict(orient="records")
    else:
        full_records = []

    weather_records = fetch_weather(config)

    return full_records + weather_records
