import os
import alpaca_trade_api as tradeapi


def execute_paper_trade(ticker, action):
    """
    Executes a paper trade on Alpaca using a Bracket Order (Auto SL/TP).
    Only executes if the ticker is a valid US stock and we don't already hold it.
    """
    alpaca_key = os.environ.get("ALPACA_KEY")
    alpaca_secret = os.environ.get("ALPACA_SECRET")

    if not alpaca_key or not alpaca_secret:
        return  # Silently skip if API keys aren't set

    # Initialize Alpaca Paper Trading Client
    api = tradeapi.REST(
        key_id=alpaca_key,
        secret_key=alpaca_secret,
        base_url="https://paper-api.alpaca.markets",
        api_version="v2",
    )

    # Clean the ticker (Yahoo uses '.', Alpaca doesn't like international suffixes)
    # We will just try the raw ticker. If it's foreign, it will fail safely in step 2.
    clean_ticker = ticker.split(".")[0]

    # 1. Check if we already hold an open position
    try:
        api.get_position(clean_ticker)
        print(
            f"  [ALPACA] Already holding open position for {clean_ticker}. Skipping new entry."
        )
        return
    except tradeapi.rest.APIError as e:
        # A 404 error means position does not exist, which is what we want!
        if getattr(e, "status_code", None) != 404:
            return

    # 2. Get current price to calculate Shares, Stop Loss, and Take Profit
    try:
        latest_trade = api.get_latest_trade(clean_ticker)
        current_price = latest_trade.price
    except Exception:
        print(
            f"  [ALPACA WARN] Could not fetch data for {clean_ticker}. Likely a non-US equity."
        )
        return

    if current_price <= 0:
        return

    # 3. Position Sizing & Bracket Math
    target_position_size_usd = 1000.0  # Risking $1,000 of paper money per trade
    qty = int(target_position_size_usd / current_price)

    if qty < 1:
        print(
            f"  [ALPACA WARN] Stock {clean_ticker} is too expensive (${current_price}) for a $1000 allocation."
        )
        return

    # Calculate +15% TP and -10% SL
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

    # 4. Fire the Bracket Order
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
        print(
            f"  [ALPACA SUCCESS] 🎯 {action} {qty}x {clean_ticker} @ ~${current_price:.2f} | TP: ${tp_price} | SL: ${sl_price}"
        )
    except Exception as e:
        print(f"  [ALPACA ERROR] Execution failed for {clean_ticker}: {e}")
