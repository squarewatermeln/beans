import os
import requests
import pandas as pd
import numpy as np
import uuid
import yfinance as yf
import alpaca_trade_api as tradeapi
from datetime import timedelta
from sqlalchemy import create_engine, pool, text


# --- NEW UPGRADE 2.1: Automated Per-Ticker FX Scalpel ---
# Maps Yahoo Finance exchange suffixes to their local currency vs USD pair
EXCHANGE_FX_MAP = {
    "JK": "IDR=X",  # Jakarta (Indonesian Rupiah)
    "KL": "MYR=X",  # Kuala Lumpur (Malaysian Ringgit)
    "SI": "SGD=X",  # Singapore (Singapore Dollar)
    "NS": "INR=X",  # National Stock Exchange India (Rupee)
    "BO": "INR=X",  # Bombay Stock Exchange (Rupee)
    "SA": "BRL=X",  # Sao Paulo (Brazilian Real)
    "BR": "EURUSD=X",  # Brussels (Euro)
    "SZ": "CNY=X",  # Shenzhen (Chinese Yuan)
    "SS": "CNY=X",  # Shanghai (Chinese Yuan)
    "L": "GBP=X",  # London (British Pound)
    "PA": "EURUSD=X",  # Paris (Euro)
}


def check_stock_specific_fx_risk(ticker):
    try:
        parts = ticker.split(".")
        if len(parts) < 2:
            return ""  # US Stock, no FX risk

        suffix = parts[-1].upper()
        currency_pair = EXCHANGE_FX_MAP.get(suffix)

        if not currency_pair:
            return ""

        fx = yf.Ticker(currency_pair)
        hist = fx.history(period="1mo")
        if hist.empty:
            return ""

        start_price = hist["Close"].iloc[0]
        end_price = hist["Close"].iloc[-1]
        pct_change = ((end_price - start_price) / start_price) * 100

        if pct_change > 5.0:
            return f" [⚠️ FX DRAG: Local currency collapsing -{pct_change:.1f}%]"
        else:
            return ""
    except Exception:
        return ""


# --- EXISTING UPGRADE: Alpha Decay Checker ---
def check_alpha_decay(ticker, action):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1mo")
        if hist.empty:
            return ""

        start_price = hist["Close"].iloc[0]
        end_price = hist["Close"].iloc[-1]
        pct_change = ((end_price - start_price) / start_price) * 100

        if action == "LONG" and pct_change > 15.0:
            return f" [⚠️ CROWDED: Already UP {pct_change:.1f}% this month]"
        elif action == "SHORT" and pct_change < -15.0:
            return f" [⚠️ CROWDED: Already DOWN {pct_change:.1f}% this month]"

        return f" [✅ PRISTINE: Moved {pct_change:.1f}% this month]"
    except Exception:
        return ""


# --- EXISTING UPGRADE: Implied Volatility (Options) Scanner ---
def check_options_iv(ticker_symbol):
    try:
        stock = yf.Ticker(ticker_symbol)
        exps = stock.options
        if not exps:
            return ""

        nearest_exp = exps[0]
        chain = stock.option_chain(nearest_exp)

        hist = stock.history(period="1d")
        if hist.empty:
            return ""
        current_price = hist["Close"].iloc[-1]

        calls = chain.calls
        calls["distance"] = abs(calls["strike"] - current_price)
        atm_call = calls.loc[calls["distance"].idxmin()]

        iv = atm_call["impliedVolatility"]

        if pd.isna(iv) or iv < 0.01:
            return ""
        iv_pct = iv * 100

        if iv_pct > 50.0:
            return f" [🚨 IV: {iv_pct:.0f}% (EXPENSIVE) -> TRADE STOCK]"
        else:
            return f" [🎯 IV: {iv_pct:.0f}% (CHEAP) -> BUY OPTIONS]"
    except Exception:
        return ""


# ---------------------------------------------------------
# --- TELEGRAM HELPER ---
def send_telegram_alert(message_text):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(
        url, json={"chat_id": chat_id, "text": message_text, "parse_mode": "HTML"}
    )


# ---------------------------------------------------------
# --- ALPACA PAPER TRADING EXECUTION ---
def get_alpaca_api():
    alpaca_key = os.environ.get("ALPACA_KEY")
    alpaca_secret = os.environ.get("ALPACA_SECRET")
    if not alpaca_key or not alpaca_secret:
        return None
    return tradeapi.REST(
        key_id=alpaca_key,
        secret_key=alpaca_secret,
        base_url="https://paper-api.alpaca.markets",
        api_version="v2",
    )


def execute_paper_trade(ticker, action):
    api = get_alpaca_api()
    if not api:
        return

    clean_ticker = ticker.split(".")[0]

    # 1. Check if we already hold an open position
    try:
        api.get_position(clean_ticker)
        print(f"  [ALPACA] Already holding open position for {clean_ticker}. Skipping.")
        return
    except tradeapi.rest.APIError as e:
        if getattr(e, "status_code", None) != 404:
            return

    # 2. Get current price
    try:
        latest_trade = api.get_latest_trade(clean_ticker)
        current_price = latest_trade.price
    except Exception:
        print(
            f"  [ALPACA WARN] Could not fetch data for {clean_ticker}. Likely non-US equity."
        )
        return

    if current_price <= 0:
        return

    # 3. Position Sizing & Bracket Math (Risking $1,000 per trade)
    target_position_size_usd = 1000.0
    qty = int(target_position_size_usd / current_price)
    if qty < 1:
        return

    # Set Stop Loss / Take Profit percentages
    if action == "LONG":
        side = "buy"
        tp_price = round(current_price * 1.15, 2)
        sl_price = round(current_price * 0.90, 2)
    elif action == "SHORT":
        side = "sell"
        tp_price = round(current_price * 0.85, 2)
        sl_price = round(current_price * 1.10, 2)
    else:
        return

    # 4. Fire the Bracket Order & Send Notification
    try:
        api.submit_order(
            symbol=clean_ticker,
            qty=qty,
            side=side,
            type="market",
            time_in_force="gtc",
            order_class="bracket",
            take_profit=dict(limit_price=tp_price),
            stop_loss=dict(stop_price=sl_price, limit_price=sl_price),
        )

        # Send dedicated trade execution alert
        icon = "🐻" if action == "SHORT" else "🐂"
        trade_msg = f"⚡ <b>PAPER TRADE EXECUTED</b> ⚡\n\n"
        trade_msg += f"{icon} <b>Action:</b> {action} {qty}x {clean_ticker}\n"
        trade_msg += f"💵 <b>Fill Price:</b> ~${current_price:.2f}\n"
        trade_msg += f"🎯 <b>Take Profit:</b> ${tp_price:.2f}\n"
        trade_msg += f"🛡️ <b>Stop Loss:</b> ${sl_price:.2f}"
        send_telegram_alert(trade_msg)
        print(trade_msg.replace("<b>", "").replace("</b>", ""))

    except Exception as e:
        print(f"  [ALPACA ERROR] Execution failed for {clean_ticker}: {e}")


def report_portfolio_performance():
    api = get_alpaca_api()
    if not api:
        return

    try:
        account = api.get_account()
        equity = float(account.equity)

        # Alpaca paper accounts default to a $100,000 starting balance
        start_balance = 100000.0
        pct_change = ((equity - start_balance) / start_balance) * 100

        msg = f"📊 <b>Daily Portfolio Update</b> 📊\n\n"
        msg += f"💰 <b>Total Equity:</b> ${equity:,.2f}\n"
        msg += f"📈 <b>All-Time Return:</b> {pct_change:+.2f}%\n"
        msg += f"💵 <b>Buying Power:</b> ${float(account.buying_power):,.2f}"

        send_telegram_alert(msg)
    except Exception as e:
        print(f"  [ALPACA ERROR] Could not fetch portfolio status: {e}")


# ---------------------------------------------------------


def evaluate_and_execute(df: pd.DataFrame, config: dict):
    commodity = config["commodity_name"]
    thresh = config["thresholds"]
    matrix = config["causal_matrix"]

    if df.empty:
        print(f"[WARN] No data available to evaluate for {commodity}")
        return

    df["Datetime"] = pd.to_datetime(df["Datetime"])
    weather_df = df[df["Source"] == "Weather"].copy()

    sat_df = df[df["Source"].isin(["Optical (S2)", "Radar (S1)"])]
    if sat_df.empty:
        print(f"[WARN] No satellite data for {commodity}")
        return
    latest_date = sat_df["Datetime"].max()
    current_month = latest_date.month
    current_year = latest_date.year

    # --- UPGRADE: 5-Year True Z-Score Math for Optical ---
    opt_df = df[df["Source"] == "Optical (S2)"].dropna(subset=["PSSR"]).copy()
    opt_df["Date"] = opt_df["Datetime"].dt.date
    opt_df = (
        opt_df.groupby("Date").agg({"Datetime": "first", "PSSR": "mean"}).reset_index()
    )

    current_opt = opt_df[opt_df["Datetime"].dt.year == current_year].copy()
    hist_opt = opt_df[
        (opt_df["Datetime"].dt.month == current_month)
        & (opt_df["Datetime"].dt.year < current_year)
    ]

    if not current_opt.empty:
        if not hist_opt.empty and len(hist_opt) >= 3:
            hist_mean = hist_opt["PSSR"].mean()
            hist_std = hist_opt["PSSR"].std()
            current_opt["PSSR_Z"] = (current_opt["PSSR"] - hist_mean) / (
                hist_std if hist_std != 0 else np.nan
            )
        else:
            current_opt["PSSR_Z"] = (
                current_opt["PSSR"]
                - current_opt["PSSR"].rolling(3, min_periods=1).mean()
            ) / current_opt["PSSR"].rolling(3, min_periods=1).std()

        current_opt["PSSR_Velocity"] = current_opt["PSSR_Z"].diff(periods=2)
        latest_opt = current_opt.iloc[-1]
    else:
        latest_opt = None

    # --- UPGRADE: 5-Year True Z-Score Math for Radar ---
    rad_df = df[df["Source"] == "Radar (S1)"].dropna(subset=["VH_VV_Ratio"]).copy()
    rad_df["Date"] = rad_df["Datetime"].dt.date
    rad_df = (
        rad_df.groupby("Date")
        .agg({"Datetime": "first", "VH_VV_Ratio": "mean"})
        .reset_index()
    )

    current_rad = rad_df[rad_df["Datetime"].dt.year == current_year].copy()
    hist_rad = rad_df[
        (rad_df["Datetime"].dt.month == current_month)
        & (rad_df["Datetime"].dt.year < current_year)
    ]

    if not current_rad.empty:
        if not hist_rad.empty and len(hist_rad) >= 3:
            hist_mean = hist_rad["VH_VV_Ratio"].mean()
            hist_std = hist_rad["VH_VV_Ratio"].std()
            current_rad["Radar_Z"] = (current_rad["VH_VV_Ratio"] - hist_mean) / (
                hist_std if hist_std != 0 else np.nan
            )
        else:
            current_rad["Radar_Z"] = (
                current_rad["VH_VV_Ratio"]
                - current_rad["VH_VV_Ratio"].rolling(3, min_periods=1).mean()
            ) / current_rad["VH_VV_Ratio"].rolling(3, min_periods=1).std()

        current_rad["Radar_Velocity"] = current_rad["Radar_Z"].diff(periods=2)
        latest_rad = current_rad.iloc[-1]
    else:
        latest_rad = None

    pssr_z = (
        latest_opt["PSSR_Z"]
        if latest_opt is not None and pd.notna(latest_opt["PSSR_Z"])
        else np.nan
    )
    radar_z = (
        latest_rad["Radar_Z"]
        if latest_rad is not None and pd.notna(latest_rad["Radar_Z"])
        else np.nan
    )
    pssr_vel = (
        latest_opt["PSSR_Velocity"]
        if latest_opt is not None and pd.notna(latest_opt["PSSR_Velocity"])
        else np.nan
    )
    radar_vel = (
        latest_rad["Radar_Velocity"]
        if latest_rad is not None and pd.notna(latest_rad["Radar_Velocity"])
        else np.nan
    )

    # Historical Weather
    past_10d = weather_df[
        (weather_df["Datetime"] <= latest_date)
        & (weather_df["Datetime"] >= latest_date - timedelta(days=10))
    ]
    min_temp = past_10d["Temperature_C"].min() if not past_10d.empty else np.nan
    max_temp = past_10d["Temperature_C"].max() if not past_10d.empty else np.nan

    # 7-Day Forecast
    future_7d = weather_df[
        (weather_df["Datetime"] > latest_date)
        & (weather_df["Datetime"] <= latest_date + timedelta(days=7))
    ]
    forecast_min_temp = (
        future_7d["Temperature_C"].min() if not future_7d.empty else np.nan
    )
    forecast_max_temp = (
        future_7d["Temperature_C"].max() if not future_7d.empty else np.nan
    )

    # Decision Logic
    z_threshold = config["thresholds"]["z_score_trigger"]

    sat_disaster = (pd.notna(pssr_z) and pssr_z <= -z_threshold) or (
        pd.notna(radar_z) and radar_z <= -z_threshold
    )
    velocity_crash = (pd.notna(pssr_vel) and pssr_vel <= -0.8) or (
        pd.notna(radar_vel) and radar_vel <= -0.8
    )
    sat_bumper = (pd.notna(pssr_z) and pssr_z >= z_threshold) or (
        pd.notna(radar_z) and radar_z >= z_threshold
    )

    weather_freeze = pd.notna(min_temp) and min_temp <= config["thresholds"]["frost_c"]
    weather_drought = (
        pd.notna(max_temp) and max_temp >= config["thresholds"]["drought_temp_c"]
    )

    forecast_freeze = (
        pd.notna(forecast_min_temp)
        and forecast_min_temp <= config["thresholds"]["frost_c"]
    )
    forecast_drought = (
        pd.notna(forecast_max_temp)
        and forecast_max_temp >= config["thresholds"]["drought_temp_c"]
    )

    crop_is_weakening = (pd.notna(pssr_z) and pssr_z < 0) or (
        pd.notna(radar_z) and radar_z < 0
    )

    # Final Execution Decision
    decision = "HOLD"

    if velocity_crash and (weather_freeze or weather_drought):
        decision = "SCENARIO_A_EARLY_WARNING"
    elif crop_is_weakening and (forecast_freeze or forecast_drought):
        decision = "SCENARIO_A_FORECAST_FRONT_RUN"
    elif sat_disaster and (weather_freeze or weather_drought):
        decision = "SCENARIO_A"
    elif sat_bumper and not (weather_freeze or weather_drought):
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
                with engine.connect() as conn:
                    try:
                        conn.execute(
                            text(
                                'ALTER TABLE bot_audit_log ADD PRIMARY KEY ("Log_ID");'
                            )
                        )
                        conn.commit()
                    except Exception:
                        pass
            except Exception as e:
                print(f"  [ERROR] Audit log write failed: {e}")

    # Telegram Execution
    active_z = pssr_z if pd.notna(pssr_z) else radar_z
    if decision == "HOLD":
        print(f"⏸️ HOLD: {commodity} | Temp: {min_temp}°C | Z: {active_z:.2f}")
    else:
        if "EARLY_WARNING" in decision or "FORECAST_FRONT_RUN" in decision:
            matrix_key = "SCENARIO_A"
        else:
            matrix_key = decision

        msg = f"🚨 <b>{decision.replace('_', ' ')}: {commodity}</b> 🚨\n📅 {today_str}\n🌡️ {min_temp:.1f}°C | 📡 Z: {active_z:.2f}\n\n"

        for t in matrix[matrix_key]["Trades"]:
            icon = "🔴" if t["Action"] == "SHORT" else "🟢"

            fx_warning = check_stock_specific_fx_risk(t["Ticker"])
            decay_warning = check_alpha_decay(t["Ticker"], t["Action"])
            iv_warning = check_options_iv(t["Ticker"])

            # --- THE NEW SCALPEL: EXECUTE IF PRISTINE ---
            if "PRISTINE" in decay_warning:
                execute_paper_trade(t["Ticker"], t["Action"])

            msg += f"{icon} <b>{t['Action']}</b> {t['Ticker']}{fx_warning}{decay_warning}{iv_warning} | {t['Rationale']}\n"

        print(msg.replace("<b>", "").replace("</b>", ""))
        send_telegram_alert(msg)
