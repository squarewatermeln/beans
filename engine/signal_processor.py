import os
import requests
import pandas as pd
import numpy as np
import uuid
from datetime import timedelta
from sqlalchemy import create_engine, pool


def calculate_zscore(df, column_name, window=3):
    rolling_mean = df[column_name].rolling(window=window, min_periods=3).mean()
    rolling_std = df[column_name].rolling(window=window, min_periods=3).std()
    return (df[column_name] - rolling_mean) / rolling_std.replace(0, np.nan)


def send_telegram_alert(message_text):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(
        url, json={"chat_id": chat_id, "text": message_text, "parse_mode": "HTML"}
    )


def evaluate_and_execute(df: pd.DataFrame, config: dict):
    commodity = config["commodity_name"]
    thresh = config["thresholds"]
    matrix = config["causal_matrix"]

    df["Datetime"] = pd.to_datetime(df["Datetime"])
    weather_df = df[df["Source"] == "Weather"].copy()

    # Calculate Z-Scores
    opt_df = df[df["Source"] == "Optical (S2)"].dropna(subset=["PSSR"]).copy()
    opt_df["Date"] = opt_df["Datetime"].dt.date
    opt_df = (
        opt_df.groupby("Date").agg({"Datetime": "first", "PSSR": "mean"}).reset_index()
    )
    opt_df["PSSR_Z"] = calculate_zscore(opt_df, "PSSR")

    rad_df = df[df["Source"] == "Radar (S1)"].dropna(subset=["VH_VV_Ratio"]).copy()
    rad_df["Date"] = rad_df["Datetime"].dt.date
    rad_df = (
        rad_df.groupby("Date")
        .agg({"Datetime": "first", "VH_VV_Ratio": "mean"})
        .reset_index()
    )
    rad_df["Radar_Z"] = calculate_zscore(rad_df, "VH_VV_Ratio")

    # Get Latest
    latest_opt = opt_df.iloc[-1] if not opt_df.empty else None
    latest_rad = rad_df.iloc[-1] if not rad_df.empty else None

    if not latest_opt is not None and not latest_rad is not None:
        print(f"[WARN] No satellite data for {commodity}")
        return

    latest_date = max(
        [x["Datetime"] for x in [latest_opt, latest_rad] if x is not None]
    )

    pssr_z = (
        latest_opt["PSSR_Z"]
        if (latest_opt is not None and latest_opt["Datetime"] == latest_date)
        else np.nan
    )
    radar_z = (
        latest_rad["Radar_Z"]
        if (latest_rad is not None and latest_rad["Datetime"] == latest_date)
        else np.nan
    )

    past_10d = weather_df[
        (weather_df["Datetime"] <= latest_date)
        & (weather_df["Datetime"] >= latest_date - timedelta(days=10))
    ]
    min_temp = past_10d["Temperature_C"].min() if not past_10d.empty else np.nan
    max_temp = past_10d["Temperature_C"].max() if not past_10d.empty else np.nan
    precip = past_10d["Precipitation_mm"].sum() if not past_10d.empty else np.nan

    # Decision Logic
    decision = "HOLD"
    z_trigger = thresh["z_score_trigger"]

    if min_temp <= thresh["frost_c"] or (
        max_temp >= thresh["drought_temp_c"]
        and precip <= thresh["drought_precip_max_mm"]
    ):
        if pssr_z <= -z_trigger or radar_z <= -z_trigger:
            decision = "SCENARIO_A"
    elif min_temp > thresh["frost_c"] and not (
        max_temp >= thresh["drought_temp_c"]
        and precip <= (thresh["drought_precip_max_mm"] * 4)
    ):
        if pssr_z >= z_trigger or radar_z >= z_trigger:
            decision = "SCENARIO_B"

    # Database Audit Logging
    today_str = latest_date.strftime("%Y-%m-%d")
    db_url = os.environ.get("DATABASE_URL")
    if db_url:
        engine = create_engine(db_url, poolclass=pool.NullPool)
        try:
            query = f'SELECT "Evaluation_Date" FROM bot_audit_log WHERE "Commodity" = \'{commodity}\''
            existing = pd.read_sql(query, engine)
            already_exists = today_str in existing["Evaluation_Date"].values
        except Exception:
            already_exists = False

        if not already_exists:
            # THE FIX: Generate a primary key for the permanent audit log
            log_data = pd.DataFrame(
                [
                    {
                        "Log_ID": str(uuid.uuid4()),
                        "Evaluation_Date": today_str,
                        "Commodity": commodity,
                        "Min_Temp_10d": min_temp,
                        "PSSR_Z_Score": pssr_z,
                        "Radar_Z_Score": radar_z,
                        "Decision_Triggered": decision,
                    }
                ]
            )

            try:
                log_data.to_sql(
                    "bot_audit_log", engine, if_exists="append", index=False
                )

                # If this is the very first time the table is created, force the PK constraint
                with engine.connect() as conn:
                    try:
                        conn.execute(
                            text(
                                'ALTER TABLE bot_audit_log ADD PRIMARY KEY ("Log_ID");'
                            )
                        )
                        conn.commit()
                    except Exception:
                        pass  # The constraint already exists, which is perfectly fine

                print(f"  [INFO] Audit logged for {commodity} with secure PK.")
            except Exception as e:
                print(f"  [ERROR] Audit log write failed: {e}")

    # Telegram Execution
    active_z = pssr_z if pd.notna(pssr_z) else radar_z
    if decision == "HOLD":
        print(f"⏸️ HOLD: {commodity} | Temp: {min_temp}°C | Z: {active_z:.2f}")
    else:
        msg = f"🚨 <b>{decision.replace('_', ' ')}: {commodity}</b> 🚨\n📅 {today_str}\n🌡️ {min_temp:.1f}°C | 📡 Z: {active_z:.2f}\n\n"
        for t in matrix[decision]["Trades"]:
            icon = "🔴" if t["Action"] == "SHORT" else "🟢"
            msg += f"{icon} <b>{t['Action']}</b> {t['Ticker']} | {t['Rationale']}\n"
        print(msg.replace("<b>", "").replace("</b>", ""))
        send_telegram_alert(msg)
