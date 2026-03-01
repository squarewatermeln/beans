import warnings
import requests
import rasterio
import numpy as np
import pandas as pd
import planetary_computer as pc
import rioxarray  # noqa: F401
import xarray as xr
from datetime import datetime, timedelta, timezone
from pystac_client import Client

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TEST_2021_DATA = False  # Set to False for standard Live deployment


def _build_time_range(config: dict) -> str:
    if TEST_2021_DATA:
        return "2021-06-15/2021-08-15"
    else:
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=config["lookback_days"])
        return f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"


def fetch_weather(config: dict) -> list[dict]:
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

    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    records = []
    for t, temp, precip in zip(
        data["time"], data["temperature_2m"], data["precipitation"]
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


def load_band(item, band_key: str, bbox: list) -> xr.DataArray:
    href = item.assets[band_key].href
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS="tif,tiff",
        VSI_CACHE=True,
    )
    with env:
        with rioxarray.open_rasterio(href, overview_level=2) as da:
            da_clipped = da.rio.clip_box(*bbox, crs="EPSG:4326")
            da_loaded = da_clipped.squeeze("band", drop=True).astype(np.float32).load()
    return da_loaded


def fetch_satellite(config: dict) -> list[dict]:
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)
    time_range = _build_time_range(config)
    bbox = config["bbox"]
    records = []

    # Optical
    search_opt = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=time_range,
        query={"eo:cloud_cover": {"lt": 20}},
    )
    for item in list(search_opt.items()):
        try:
            signed = pc.sign(item)
            red = load_band(signed, "B04", bbox)
            nir = load_band(signed, "B08", bbox)
            nir = nir.rio.reproject_match(red)
            valid = (red > 0) & (nir > 0)
            red_v, nir_v = red.where(valid), nir.where(valid)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ndvi = float(np.nanmean(((nir_v - red_v) / (nir_v + red_v)).values))
                pssr = float(np.nanmean((nir_v / red_v).values))

            records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": item.datetime.strftime("%Y-%m-%d %H:%M"),
                    "Source": "Optical (S2)",
                    "NDVI": round(ndvi, 4),
                    "PSSR": round(pssr, 4),
                }
            )
        except Exception:
            pass

    # Radar
    search_sar = catalog.search(
        collections=["sentinel-1-rtc"], bbox=bbox, datetime=time_range
    )
    for item in list(search_sar.items()):
        try:
            signed = pc.sign(item)
            vv = load_band(signed, "vv", bbox)
            vh = load_band(signed, "vh", bbox)
            vh = vh.rio.reproject_match(vv)
            valid = (vv > 0) & (vh > 0)
            vv_v, vh_v = vv.where(valid), vh.where(valid)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vh_vv = float(np.nanmean((vh_v / vv_v).values))

            records.append(
                {
                    "Commodity": config["commodity_name"],
                    "Datetime": item.datetime.strftime("%Y-%m-%d %H:%M"),
                    "Source": "Radar (S1)",
                    "VH_VV_Ratio": round(vh_vv, 4),
                }
            )
        except Exception:
            pass

    return records
