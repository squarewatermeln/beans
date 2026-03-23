import os
import json
import glob
import time
import pandas as pd
from engine.data_fetcher import fetch_satellite
from engine.signal_processor import evaluate_and_execute, report_portfolio_performance


def main():
    print("[INFO] Waking up Quant Engine...")

    config_files = glob.glob("configs/*.json")
    if not config_files:
        print("[ERROR] No configuration files found in /configs/")
        return

    for file_path in config_files:
        with open(file_path, "r") as f:
            config = json.load(f)

        commodity = config["commodity_name"]
        print(f"\n=========================================")
        print(f" 🌾 INITIALIZING STRATEGY: {commodity}")
        print(f"=========================================")

        print(f"  [NETWORK] Initiating Stateful Delta Fetch...")

        # fetch_satellite now handles weather, satellite, database reads, and database writes internally!
        crop_records = fetch_satellite(config)

        if not crop_records:
            print(f"  [WARN] No data retrieved for {commodity}. Skipping to next.")
            continue

        # Stamp every row with the exact geographical bounding box
        for record in crop_records:
            record["Bounding_Box"] = str(config["bbox"])

        # Process Signals
        df_crop = pd.DataFrame(crop_records)
        evaluate_and_execute(df_crop, config)

        print(f"  [INFO] Resting for 15 seconds to prevent API rate-limiting...")
        time.sleep(15)

    print("\n[SUCCESS] Global Quant Engine sweep complete.")

    # --- NEW: Daily Portfolio Telegram Ping ---
    print("[INFO] Generating Daily Portfolio Report...")
    report_portfolio_performance()

    print("[INFO] Entering sleep mode.")


if __name__ == "__main__":
    main()
