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


def generate_grid_chunks(bbox: list, chunk_size=0.3) -> list[list]:
    """
    Breaks a massive bounding box into an exhaustive grid of memory-safe chunks.
    No random sampling. Covers 100% of the area.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    width = max_lon - min_lon
    height = max_lat - min_lat

    # If the box is already small (e.g., Brazil), just return it as a single chunk
    if width <= chunk_size * 1.2 and height <= chunk_size * 1.2:
        return [bbox]

    # Calculate how many chunks we need to cover the whole area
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
            # Cloud Optimized GeoTIFF magic: It only downloads the bytes for the sub_bbox!
            da_clipped = da.rio.clip_box(*sub_bbox, crs="EPSG:4326")
            da_loaded = da_clipped.squeeze("band", drop=True).astype(np.float32).load()
    return da_loaded


def fetch_satellite(config: dict) -> list[dict]:
    catalog = Client.open(STAC_API_URL, modifier=pc.sign_inplace)
    time_range = _build_time_range(config)
    main_bbox = config["bbox"]
    records = []

    # 1. Segment the area into exhaustive memory-safe chunks
    grid_bboxes = generate_grid_chunks(main_bbox)
    print(
        f"  [INFO] Bounding box mathematically chunked into {len(grid_bboxes)} full-coverage zones."
    )

    # Optical
    search_opt = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=main_bbox,
        datetime=time_range,
        query={"eo:cloud_cover": {"lt": 20}},
    )
    for item in list(search_opt.items()):
        ndvis, pssrs = [], []
        try:
            signed = pc.sign(item)
            for s_box in grid_bboxes:
                try:
                    red = load_band(signed, "B04", s_box)
                    nir = load_band(signed, "B08", s_box)
                    nir = nir.rio.reproject_match(red)
                    valid = (red > 0) & (nir > 0)
                    red_v, nir_v = red.where(valid), nir.where(valid)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        # Calculate mean for this specific tiny box and store it
                        ndvis.append(
                            float(
                                np.nanmean(((nir_v - red_v) / (nir_v + red_v)).values)
                            )
                        )
                        pssrs.append(float(np.nanmean((nir_v / red_v).values)))
                except Exception:
                    pass  # Skip if this specific chunk has no valid data for this pass

            # Average ALL the chunks together to get the true, 100% coverage daily signal
            if ndvis and pssrs:
                records.append(
                    {
                        "Commodity": config["commodity_name"],
                        "Datetime": item.datetime.strftime("%Y-%m-%d %H:%M"),
                        "Source": "Optical (S2)",
                        "NDVI": round(np.nanmean(ndvis), 4),
                        "PSSR": round(np.nanmean(pssrs), 4),
                    }
                )
        except Exception as e:
            print(f"  [WARN] Failed to process Optical scene: {e}")

    # Radar
    search_sar = catalog.search(
        collections=["sentinel-1-rtc"], bbox=main_bbox, datetime=time_range
    )
    for item in list(search_sar.items()):
        vh_vvs = []
        try:
            signed = pc.sign(item)
            for s_box in grid_bboxes:
                try:
                    vv = load_band(signed, "vv", s_box)
                    vh = load_band(signed, "vh", s_box)
                    vh = vh.rio.reproject_match(vv)
                    valid = (vv > 0) & (vh > 0)
                    vv_v, vh_v = vv.where(valid), vh.where(valid)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        vh_vvs.append(float(np.nanmean((vh_v / vv_v).values)))
                except Exception:
                    pass

            if vh_vvs:
                records.append(
                    {
                        "Commodity": config["commodity_name"],
                        "Datetime": item.datetime.strftime("%Y-%m-%d %H:%M"),
                        "Source": "Radar (S1)",
                        "VH_VV_Ratio": round(np.nanmean(vh_vvs), 4),
                    }
                )
        except Exception as e:
            print(f"  [WARN] Failed to process Radar scene: {e}")

    return records
