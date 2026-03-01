import os
import json
import glob
import time
import uuid
import pandas as pd
from sqlalchemy import create_engine, pool, text
from engine.data_fetcher import fetch_weather, fetch_satellite
from engine.signal_processor import evaluate_and_execute


def main():
    print("[INFO] Waking up Quant Engine...")

    config_files = glob.glob("configs/*.json")
    if not config_files:
        print("[ERROR] No configuration files found in /configs/")
        return

    db_url = os.environ.get("DATABASE_URL")
    engine = create_engine(db_url, poolclass=pool.NullPool) if db_url else None

    all_data_records = []

    for file_path in config_files:
        with open(file_path, "r") as f:
            config = json.load(f)

        commodity = config["commodity_name"]
        print(f"\n=========================================")
        print(f" 🌾 INITIALIZING STRATEGY: {commodity}")
        print(f"=========================================")

        print(f"  [NETWORK] Requesting Open-Meteo weather data...")
        weather_data = fetch_weather(config)

        print(f"  [NETWORK] Requesting Microsoft Planetary Computer STAC catalog...")
        satellite_data = fetch_satellite(config)

        crop_records = weather_data + satellite_data
        if not crop_records:
            print(f"  [WARN] No data retrieved for {commodity}. Skipping to next.")
            continue

        # THE FIX: Stamp every row with the exact geographical bounding box
        for record in crop_records:
            record["Bounding_Box"] = str(config["bbox"])

        all_data_records.extend(crop_records)

        # Process Signals
        df_crop = pd.DataFrame(crop_records)
        evaluate_and_execute(df_crop, config)

        print(f"  [INFO] Resting for 15 seconds to prevent API rate-limiting...")
        time.sleep(15)

    # Save all data to cloud database
    if engine and all_data_records:
        print("\n[INFO] Syncing all portfolio telemetry to Supabase...")
        df_all = pd.DataFrame(all_data_records)

        # THE FIX: Generate a cryptographic Primary Key for every single row
        df_all.insert(0, "Record_ID", [str(uuid.uuid4()) for _ in range(len(df_all))])

        # Reorder columns to put PK and BBox at the front
        cols = [
            "Record_ID",
            "Commodity",
            "Bounding_Box",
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
        df_all = (
            df_all.reindex(columns=cols)
            .sort_values(["Commodity", "Datetime"])
            .reset_index(drop=True)
        )

        try:
            # Replace the table
            df_all.to_sql("crop_health", engine, if_exists="replace", index=False)

            # THE FIX: Force PostgreSQL to recognize Record_ID as a true Primary Key
            with engine.connect() as conn:
                conn.execute(
                    text('ALTER TABLE crop_health ADD PRIMARY KEY ("Record_ID");')
                )
                conn.commit()

            print("[INFO] Database sync complete. Primary Key established.")
        except Exception as e:
            print(f"[ERROR] Database push failed: {e}")


if __name__ == "__main__":
    main()
