"""
LIVE TRADING BOT + TELEGRAM ALERTS: Cloud Edition
=========================================================
Evaluates the most recent data from Supabase, writes to a
deduplicated multi-crop audit log, and pushes alerts.
"""

import os
import requests
import pandas as pd
import numpy as np
from datetime import timedelta
from sqlalchemy import create_engine

# --- Configuration ---
COMMODITY = (
    "Brazilian Coffee"  # Change this when you clone the bot for Cocoa, Wheat, etc.
)

# --- CLOUD SECRETS (Loaded from Environment Variables) ---
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
DATABASE_URL = os.environ.get("DATABASE_URL")

# Thresholds
FROST_THRESHOLD_C = 8.0
DROUGHT_TEMP_THRESHOLD = 30.0
DROUGHT_PRECIP_MAX = 1.0

# --- Causal Matrix ---
CAUSAL_MATRIX = {
    "SCENARIO_A": {
        "Description": "Crop Failure (Frost/Drought). High 'C' prices, low physical volume.",
        "Trades": [
            {
                "Ticker": "FARM",
                "Exchange": "Nasdaq",
                "Action": "SHORT",
                "Rationale": "COGS explosion due to high green coffee prices.",
            },
            {
                "Ticker": "WEST",
                "Exchange": "Nasdaq",
                "Action": "SHORT",
                "Rationale": "EBITDA margin squeeze as input costs rise.",
            },
            {
                "Ticker": "RAIL3",
                "Exchange": "B3",
                "Action": "SHORT",
                "Rationale": "Massive volume drop in RTK hitting high fixed costs.",
            },
            {
                "Ticker": "STBP3",
                "Exchange": "B3",
                "Action": "SHORT",
                "Rationale": "Port throughput plummets.",
            },
            {
                "Ticker": "SXT",
                "Exchange": "NYSE",
                "Action": "LONG",
                "Rationale": "Surge in demand for synthetic vanillin substitutes.",
            },
            {
                "Ticker": "TET.L",
                "Exchange": "LSE",
                "Action": "LONG",
                "Rationale": "Pivot to premium natural extracts.",
            },
            {
                "Ticker": "SWP.TO",
                "Exchange": "TSX",
                "Action": "LONG",
                "Rationale": "Non-transformational tariff status protects margins.",
            },
        ],
    },
    "SCENARIO_B": {
        "Description": "Bumper Crop. Low 'C' prices, massive physical volume.",
        "Trades": [
            {
                "Ticker": "STBP3",
                "Exchange": "B3",
                "Action": "LONG",
                "Rationale": "Santos port operates at absolute capacity.",
            },
            {
                "Ticker": "RAIL3",
                "Exchange": "B3",
                "Action": "LONG",
                "Rationale": "Modal shift forces massive volumes onto the rails.",
            },
            {
                "Ticker": "JSLG3",
                "Exchange": "B3",
                "Action": "LONG",
                "Rationale": "Trucking rates spike for 'last mile' overflow.",
            },
            {
                "Ticker": "KEPL3",
                "Exchange": "B3",
                "Action": "LONG",
                "Rationale": "Storage deficit forces rapid CAPEX spending on silos.",
            },
            {
                "Ticker": "FHER3",
                "Exchange": "B3",
                "Action": "LONG",
                "Rationale": "Farmers buy massive volumes of maintenance fertilizers.",
            },
            {
                "Ticker": "FARM",
                "Exchange": "Nasdaq",
                "Action": "LONG",
                "Rationale": "Margin relief rally as cheap green coffee reduces COGS.",
            },
        ],
    },
}

DEFENSIVE_PLAYS = [
    {
        "Ticker": "NPK",
        "Exchange": "TSX",
        "Action": "HOLD",
        "Rationale": "Rare-earth discovery provides capital floor.",
    },
    {
        "Ticker": "VITT3",
        "Exchange": "B3",
        "Action": "HOLD",
        "Rationale": "Bio-inputs required regardless of weather outcome.",
    },
]


def calculate_zscore(df, column_name, window=3):
    rolling_mean = df[column_name].rolling(window=window, min_periods=3).mean()
    rolling_std = df[column_name].rolling(window=window, min_periods=3).std()
    rolling_std = rolling_std.replace(0, np.nan)
    return (df[column_name] - rolling_mean) / rolling_std


def log_to_audit(date, min_temp, max_temp, precip, pssr_z, radar_z, decision):
    """Pushes evaluation to Supabase with multi-crop deduplication."""
    if not DATABASE_URL:
        print("[WARN] No DATABASE_URL found. Skipping audit log.")
        return

    today_str = date.strftime("%Y-%m-%d")

    data = {
        "Evaluation_Date": [today_str],
        "Commodity": [COMMODITY],
        "Min_Temp_10d": [round(min_temp, 2) if pd.notna(min_temp) else None],
        "Max_Temp_10d": [round(max_temp, 2) if pd.notna(max_temp) else None],
        "Precip_10d": [round(precip, 2) if pd.notna(precip) else None],
        "PSSR_Z_Score": [round(pssr_z, 2) if pd.notna(pssr_z) else None],
        "Radar_Z_Score": [round(radar_z, 2) if pd.notna(radar_z) else None],
        "Decision_Triggered": [decision],
    }
    df_log = pd.DataFrame(data)

    try:
        engine = create_engine(DATABASE_URL)

        # --- MULTI-CROP DEDUPLICATION CHECK ---
        try:
            # Check if THIS specific crop was already logged today
            query = f'SELECT "Evaluation_Date" FROM bot_audit_log WHERE "Commodity" = \'{COMMODITY}\''
            existing_logs = pd.read_sql(query, engine)
            if today_str in existing_logs["Evaluation_Date"].values:
                print(
                    f"[INFO] Audit log for {COMMODITY} on {today_str} already exists. Skipping duplicate."
                )
                return
        except Exception:
            # Table doesn't exist yet, which is fine on the first run.
            pass

        df_log.to_sql("bot_audit_log", engine, if_exists="append", index=False)
        print(f"[INFO] {COMMODITY} audit log permanently secured in Cloud Database.")

    except Exception as e:
        print(f"[ERROR] Could not write audit log to database: {e}")


def send_telegram_alert(message_text):
    """Pushes a message string to the Telegram API."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram credentials not found in environment. Skipping alert.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message_text, "parse_mode": "HTML"}
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        print("[INFO] Telegram alert successfully dispatched to your phone.")
    except Exception as e:
        print(f"[ERROR] Failed to send Telegram alert: {e}")


def execute_and_alert(scenario_trigger, date_str, min_temp, pssr_z):
    """Builds the string and sends the alert ONLY on actionable triggers."""
    if scenario_trigger == "HOLD":
        msg = (
            f"⏸️ BOT HEARTBEAT: NO ACTION ({COMMODITY})\n"
            f"📅 Date: {date_str}\n"
            f"🌡️ Min Temp: {min_temp:.1f}°C\n"
            f"📡 Satellite Z-Score: {pssr_z:.2f}\n\n"
            f"Metrics are normal. Protecting capital."
        )
        # Print to computer terminal for local logging, but DO NOT send to phone.
        print(msg)
        return

    # If not HOLD, it's a disaster or bumper crop! Send to phone!
    matrix = CAUSAL_MATRIX[scenario_trigger]
    msg = (
        f"🚨 <b>{scenario_trigger.replace('_', ' ')} TRIGGERED: {COMMODITY}</b> 🚨\n\n"
        f"📅 <b>Date:</b> {date_str}\n"
        f"🌡️ <b>Min Temp:</b> {min_temp:.1f}°C\n"
        f"📡 <b>Satellite Z-Score:</b> {pssr_z:.2f}\n\n"
        f"<b>Environment:</b> {matrix['Description']}\n\n"
        f"<b>--- TARGET EXECUTION LIST ---</b>\n"
    )

    for trade in matrix["Trades"]:
        action_color = "🔴" if trade["Action"] == "SHORT" else "🟢"
        msg += f"{action_color} <b>{trade['Action']}</b> | {trade['Ticker']} ({trade['Exchange']})\n"

    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_alert(msg)


def main():
    print(f"[INFO] Booting Live Trading Master Engine for {COMMODITY}...")

    if not DATABASE_URL:
        print("[ERROR] DATABASE_URL not set in environment. Cannot fetch cloud data.")
        return

    try:
        engine = create_engine(DATABASE_URL)
        # We read from the cloud database instead of a local CSV
        df = pd.read_sql("crop_health", engine)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
    except Exception as e:
        print(
            f"[ERROR] Could not read 'crop_health' from database. Did you run the pipeline? {e}"
        )
        return

    weather_df = df[df["Source"] == "Weather"].copy()

    optical_df = df[df["Source"] == "Optical (S2)"].dropna(subset=["PSSR"]).copy()
    optical_df["Date"] = optical_df["Datetime"].dt.date
    optical_df = (
        optical_df.groupby("Date")
        .agg({"Datetime": "first", "PSSR": "mean"})
        .reset_index()
    )
    optical_df["PSSR_Z"] = calculate_zscore(optical_df, "PSSR")

    radar_df = df[df["Source"] == "Radar (S1)"].dropna(subset=["VH_VV_Ratio"]).copy()
    radar_df["Date"] = radar_df["Datetime"].dt.date
    radar_df = (
        radar_df.groupby("Date")
        .agg({"Datetime": "first", "VH_VV_Ratio": "mean"})
        .reset_index()
    )
    radar_df["Radar_Z"] = calculate_zscore(radar_df, "VH_VV_Ratio")

    latest_optical = optical_df.iloc[-1] if not optical_df.empty else None
    latest_radar = radar_df.iloc[-1] if not radar_df.empty else None

    if latest_optical is not None and latest_radar is not None:
        latest_date = max(latest_optical["Datetime"], latest_radar["Datetime"])
    elif latest_optical is not None:
        latest_date = latest_optical["Datetime"]
    elif latest_radar is not None:
        latest_date = latest_radar["Datetime"]
    else:
        print("[ERROR] No satellite data available.")
        return

    latest_pssr_z = (
        latest_optical["PSSR_Z"]
        if (latest_optical is not None and latest_optical["Datetime"] == latest_date)
        else np.nan
    )
    latest_radar_z = (
        latest_radar["Radar_Z"]
        if (latest_radar is not None and latest_radar["Datetime"] == latest_date)
        else np.nan
    )

    past_10d_weather = weather_df[
        (weather_df["Datetime"] <= latest_date)
        & (weather_df["Datetime"] >= latest_date - timedelta(days=10))
    ]

    min_temp = (
        past_10d_weather["Temperature_C"].min()
        if not past_10d_weather.empty
        else np.nan
    )
    max_temp = (
        past_10d_weather["Temperature_C"].max()
        if not past_10d_weather.empty
        else np.nan
    )
    precip = (
        past_10d_weather["Precipitation_mm"].sum()
        if not past_10d_weather.empty
        else np.nan
    )

    decision = "HOLD"
    active_z_score = latest_pssr_z if pd.notna(latest_pssr_z) else latest_radar_z

    if min_temp <= FROST_THRESHOLD_C or (
        max_temp >= DROUGHT_TEMP_THRESHOLD and precip <= DROUGHT_PRECIP_MAX
    ):
        if latest_pssr_z <= -1.0 or latest_radar_z <= -1.0:
            decision = "SCENARIO_A"

    elif min_temp > FROST_THRESHOLD_C and not (
        max_temp >= DROUGHT_TEMP_THRESHOLD and precip <= (DROUGHT_PRECIP_MAX * 4)
    ):
        if latest_pssr_z >= 1.0 or latest_radar_z >= 1.0:
            decision = "SCENARIO_B"

    # 1. Log safely to Cloud DB (Deduplicated by Commodity)
    log_to_audit(
        latest_date, min_temp, max_temp, precip, latest_pssr_z, latest_radar_z, decision
    )

    # 2. Trigger Telegram (Silent if HOLD, loud if Scenario A/B)
    execute_and_alert(
        decision, latest_date.strftime("%Y-%m-%d"), min_temp, active_z_score
    )


if __name__ == "__main__":
    main()
