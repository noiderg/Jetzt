#!/usr/bin/env python3
"""
QUANT BOT v5 — Telegram + Binance
Automatischer Crypto Trading Bot
Läuft kostenlos auf Railway / Render / Replit
"""

import os
import time
import hmac
import hashlib
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from threading import Thread
import logging

# ── Logging Setup ──
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger(__name__)

# ── Config Import ──
from config import (
    BINANCE_API_KEY, BINANCE_SECRET,
    TELEGRAM_TOKEN, TELEGRAM_CHAT_ID,
    ASSETS, TIMEFRAME, RISK_PCT,
    ATR_SL_MULT, ATR_TP_MULT, ATR_TRAIL_MULT,
    MAX_DRAWDOWN_PCT, SCORE_THRESHOLD,
    STRATEGY, USE_TESTNET, CHECK_INTERVAL
)

# ── Binance Endpoints ──
BASE = "https://testnet.binance.vision" if USE_TESTNET else "https://api.binance.com"

# ══════════════════════════════════════════════════════
# BINANCE API
# ══════════════════════════════════════════════════════

def sign(params: dict) -> str:
    """HMAC-SHA256 Signierung"""
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    return hmac.new(
        BINANCE_SECRET.encode(),
        qs.encode(),
        hashlib.sha256
    ).hexdigest()

def binance_get(path: str, params: dict = {}, signed: bool = False) -> dict:
    if signed:
        params["timestamp"] = int(time.time() * 1000)
        params["recvWindow"] = 5000
        params["signature"] = sign(params)
    headers = {"X-MBX-APIKEY": BINANCE_API_KEY} if signed else {}
    r = requests.get(f"{BASE}{path}", params=params, headers=headers, timeout=10)
    r.raise_for_status()
    return r.json()

def binance_post(path: str, params: dict) -> dict:
    params["timestamp"] = int(time.time() * 1000)
    params["recvWindow"] = 5000
    params["signature"] = sign(params)
    headers = {"X-MBX-APIKEY": BINANCE_API_KEY}
    r = requests.post(f"{BASE}{path}", params=params, headers=headers, timeout=10)
    r.raise_for_status()
    return r.json()

def get_klines(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
    """Lade OHLCV Kerzendaten"""
    data = binance_get("/api/v3/klines", {
        "symbol": symbol, "interval": interval, "limit": limit
    })
    df = pd.DataFrame(data, columns=[
        "time","open","high","low","close","volume",
        "close_time","quote_vol","trades","taker_buy","taker_quote","ignore"
    ])
    for col in ["open","high","low","close","volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    # Exclude last (forming) bar — ZERO TEMPORAL LEAK
    return df.iloc[:-1].reset_index(drop=True)

def get_balance(asset: str = "USDT") -> float:
    data = binance_get("/api/v3/account", signed=True)
    for b in data["balances"]:
        if b["asset"] == asset:
            return float(b["free"])
    return 0.0

def get_price(symbol: str) -> float:
    data = binance_get("/api/v3/ticker/price", {"symbol": symbol})
    return float(data["price"])

def place_market_buy(symbol: str, usdt_amount: float) -> dict:
    price = get_price(symbol)
    # Get lot size filter
    info = binance_get("/api/v3/exchangeInfo", {"symbol": symbol})
    step = 0.00001
    for f in info["symbols"][0]["filters"]:
        if f["filterType"] == "LOT_SIZE":
            step = float(f["stepSize"])
    qty = round(usdt_amount / price / step) * step
    qty = float(f"{qty:.8f}")
    return binance_post("/api/v3/order", {
        "symbol": symbol, "side": "BUY",
        "type": "MARKET", "quantity": qty
    })

def place_market_sell(symbol: str, qty: float) -> dict:
    return binance_post("/api/v3/order", {
        "symbol": symbol, "side": "SELL",
        "type": "MARKET", "quantity": qty
    })

# ══════════════════════════════════════════════════════
# INDIKATOREN (Pandas-basiert, O(n) aber sauber)
# ══════════════════════════════════════════════════════

def calc_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_g = gain.ewm(alpha=1/period, min_periods=period).mean().iloc[-1]
    avg_l = loss.ewm(alpha=1/period, min_periods=period).mean().iloc[-1]
    if avg_l == 0: return 100.0
    return 100 - 100 / (1 + avg_g / avg_l)

def calc_stoch_rsi(close: pd.Series, period: int = 14) -> float:
    rsi_series = pd.Series([
        calc_rsi(close.iloc[:i+1], period)
        for i in range(period, len(close))
    ])
    if len(rsi_series) < period: return 50.0
    mn, mx = rsi_series.iloc[-period:].min(), rsi_series.iloc[-period:].max()
    if mx == mn: return 50.0
    return (rsi_series.iloc[-1] - mn) / (mx - mn) * 100

def calc_ema(close: pd.Series, period: int) -> float:
    return close.ewm(span=period, adjust=False).mean().iloc[-1]

def calc_atr(df: pd.DataFrame, period: int = 14) -> float:
    tr = (df["high"] - df["low"]).abs()
    return tr.ewm(span=period, adjust=False).mean().iloc[-1]

def calc_macd(close: pd.Series) -> tuple:
    e12 = close.ewm(span=12, adjust=False).mean()
    e26 = close.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd.iloc[-1], signal.iloc[-1], (macd - signal).iloc[-1]

def calc_bb(close: pd.Series, period: int = 20) -> tuple:
    sma = close.rolling(period).mean().iloc[-1]
    std = close.rolling(period).std().iloc[-1]
    upper, lower = sma + 2*std, sma - 2*std
    pct_b = (close.iloc[-1] - lower) / (upper - lower) if (upper - lower) > 0 else 0.5
    return upper, sma, lower, pct_b

def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> int:
    atr = calc_atr(df, period)
    hl2 = (df["high"].iloc[-1] + df["low"].iloc[-1]) / 2
    price = df["close"].iloc[-1]
    if price > hl2 + mult * atr: return 1
    if price < hl2 - mult * atr: return -1
    return 0

def calc_ichimoku(df: pd.DataFrame) -> dict:
    if len(df) < 52: return {"bull": False, "bear": False}
    tenkan = (df["high"].iloc[-9:].max()  + df["low"].iloc[-9:].min())  / 2
    kijun  = (df["high"].iloc[-26:].max() + df["low"].iloc[-26:].min()) / 2
    senkou_b = (df["high"].iloc[-52:].max() + df["low"].iloc[-52:].min()) / 2
    senkou_a = (tenkan + kijun) / 2
    cloud_top = max(senkou_a, senkou_b)
    cloud_bot = min(senkou_a, senkou_b)
    price = df["close"].iloc[-1]
    return {
        "bull": price > cloud_top and tenkan > kijun,
        "bear": price < cloud_bot and tenkan < kijun,
    }

def calc_adx(df: pd.DataFrame, period: int = 14) -> float:
    tr  = (df["high"] - df["low"]).abs()
    dm_p = (df["high"].diff()).clip(lower=0)
    dm_n = (-df["low"].diff()).clip(lower=0)
    atr_ = tr.ewm(span=period).mean()
    di_p = 100 * dm_p.ewm(span=period).mean() / atr_.replace(0, np.nan)
    di_n = 100 * dm_n.ewm(span=period).mean() / atr_.replace(0, np.nan)
    dx   = 100 * (di_p - di_n).abs() / (di_p + di_n).replace(0, np.nan)
    return dx.ewm(span=period).mean().iloc[-1]

# ══════════════════════════════════════════════════════
# SIGNAL ENGINE (Zero Temporal Leak)
# ══════════════════════════════════════════════════════

def compute_signal(df: pd.DataFrame) -> dict:
    """
    Berechnet Signal auf GESCHLOSSENEN Bars (df enthält keinen aktuellen Bar).
    Zero Temporal Leak garantiert.
    """
    if len(df) < 55:
        return {"signal": "HOLD", "score": 0, "conf": 0,
                "reason": f"Warm-up {len(df)}/55", "ind": {}}

    close  = df["close"]
    price  = close.iloc[-1]

    # ── Indikatoren ──
    rsi      = calc_rsi(close)
    stoch    = calc_stoch_rsi(close)
    ema9     = calc_ema(close, 9)
    ema21    = calc_ema(close, 21)
    ema50    = calc_ema(close, 50)
    _, _, macd_hist = calc_macd(close)
    _, _, _, bb_pctb = calc_bb(close)
    atr      = calc_atr(df)
    adx      = calc_adx(df)
    st       = calc_supertrend(df)
    ichi     = calc_ichimoku(df)
    vol_pct  = atr / price * 100 if price > 0 else 0

    # ── Volatilitätsfilter ──
    if vol_pct < 0.03 or vol_pct > 6.0:
        return {"signal": "HOLD", "score": 0, "conf": 0,
                "reason": f"VOL-FILTER {vol_pct:.2f}%",
                "ind": {"rsi": rsi, "atr": atr, "vol_pct": vol_pct}}

    score = 0.0
    tags  = []

    # 1. EMA Crossover (2 Punkte)
    if ema9 > ema21:   score += 2;   tags.append("EMA↑")
    else:               score -= 2;   tags.append("EMA↓")

    # 2. Preis vs EMA50 (1 Punkt)
    if price > ema50:  score += 1;   tags.append("P>EMA50")
    else:               score -= 1;   tags.append("P<EMA50")

    # 3. RSI (2.5 Punkte)
    if STRATEGY != "trend":
        if rsi < 30:    score += 2.5; tags.append("RSI-OV")
        elif rsi > 70:  score -= 2.5; tags.append("RSI-OK")
        else:           score += 0.5 if rsi > 50 else -0.5
    else:
        if 50 < rsi < 70: score += 1
        elif rsi < 50:    score -= 1

    # 4. StochRSI (1.5 Punkte)
    if stoch < 15:     score += 1.5; tags.append("StRSI↓")
    elif stoch > 85:   score -= 1.5; tags.append("StRSI↑")

    # 5. MACD Histogram (1.5 Punkte)
    if macd_hist > 0:  score += 1.5; tags.append("MACD+")
    else:               score -= 1.5; tags.append("MACD-")

    # 6. Bollinger Bands (2 Punkte)
    if bb_pctb < 0.1:  score += 2;   tags.append("BB-Lo")
    elif bb_pctb > 0.9:score -= 2;   tags.append("BB-Hi")

    # 7. Supertrend (2 Punkte)
    if st == 1:         score += 2;   tags.append("ST-Bull")
    elif st == -1:      score -= 2;   tags.append("ST-Bear")

    # 8. Ichimoku (2.5 Punkte)
    if ichi["bull"]:    score += 2.5; tags.append("Ichi-Bull")
    elif ichi["bear"]:  score -= 2.5; tags.append("Ichi-Bear")

    # 9. ADX Stärke-Multiplikator
    if adx > 30:   score *= 1.15
    elif adx < 15: score *= 0.70

    conf = min(5, round(abs(score) / 3))
    signal = "HOLD"
    if score >= SCORE_THRESHOLD:  signal = "LONG"
    if score <= -SCORE_THRESHOLD: signal = "SHORT"

    return {
        "signal": signal, "score": round(score, 2),
        "conf": conf, "reason": " · ".join(tags[:4]),
        "ind": {
            "rsi": round(rsi, 1), "stoch": round(stoch, 1),
            "ema9": round(ema9, 2), "ema21": round(ema21, 2),
            "macd_hist": round(macd_hist, 4),
            "bb_pctb": round(bb_pctb * 100, 1),
            "atr": round(atr, 2), "adx": round(adx, 1),
            "supertrend": ["BEAR","NEUTRAL","BULL"][st+1],
            "ichimoku": "BULL" if ichi["bull"] else "BEAR" if ichi["bear"] else "NEUTRAL",
            "vol_pct": round(vol_pct, 3),
        }
    }

# ══════════════════════════════════════════════════════
# TELEGRAM
# ══════════════════════════════════════════════════════

TG_BASE = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

def tg_send(text: str, parse_mode: str = "HTML"):
    try:
        requests.post(f"{TG_BASE}/sendMessage", json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": parse_mode
        }, timeout=10)
    except Exception as e:
        log.error(f"Telegram Fehler: {e}")

def tg_listen():
    """Empfange Telegram Befehle (in separatem Thread)"""
    offset = 0
    while True:
        try:
            r = requests.get(f"{TG_BASE}/getUpdates",
                             params={"offset": offset, "timeout": 30}, timeout=35)
            updates = r.json().get("result", [])
            for upd in updates:
                offset = upd["update_id"] + 1
                msg = upd.get("message", {}).get("text", "").strip().lower()
                handle_command(msg)
        except Exception as e:
            log.error(f"Telegram Listener Fehler: {e}")
            time.sleep(5)

def handle_command(cmd: str):
    global BOT_PAUSED
    if cmd == "/status":
        send_status()
    elif cmd == "/pause":
        BOT_PAUSED = True
        tg_send("⏸ <b>Bot pausiert</b> — /resume zum Fortfahren")
    elif cmd == "/resume":
        BOT_PAUSED = False
        tg_send("▶️ <b>Bot fortgesetzt</b>")
    elif cmd == "/close":
        close_all_positions("Manueller Befehl")
        tg_send("🔴 <b>Alle Positionen geschlossen</b>")
    elif cmd == "/help":
        tg_send(
            "📋 <b>QUANT BOT Befehle:</b>\n\n"
            "/status — Aktueller Status\n"
            "/pause  — Bot pausieren\n"
            "/resume — Bot fortsetzen\n"
            "/close  — Alle Positionen schließen\n"
            "/help   — Diese Hilfe"
        )

def send_status():
    pval  = portfolio_value()
    pnl   = pval - STATE["init_capital"]
    pnl_p = pnl / STATE["init_capital"] * 100
    dd    = STATE["drawdown"] * 100
    wins  = STATE["wins"]
    total = STATE["wins"] + STATE["losses"]
    wr    = wins / total * 100 if total > 0 else 0

    pos_txt = "Keine"
    if STATE["position"]:
        p = STATE["position"]
        price = get_price(p["symbol"])
        unreal = (price - p["entry"]) * p["qty"]
        pos_txt = (f"{p['symbol']} | Entry: ${p['entry']:.2f}\n"
                   f"   SL: ${p['sl']:.2f} | TP: ${p['tp']:.2f}\n"
                   f"   Unreal.: ${unreal:+.2f}")

    tg_send(
        f"📊 <b>QUANT BOT Status</b>\n\n"
        f"💰 Kapital: <b>${pval:.2f}</b>\n"
        f"📈 P&L: <b>${pnl:+.2f} ({pnl_p:+.1f}%)</b>\n"
        f"📉 Drawdown: <b>{dd:.1f}%</b>\n"
        f"🎯 Win Rate: <b>{wr:.0f}%</b> ({total} Trades)\n"
        f"⚙️ Strategie: <b>{STRATEGY.upper()}</b>\n"
        f"📍 Position: <b>{pos_txt}</b>\n"
        f"{'⏸ PAUSIERT' if BOT_PAUSED else '▶️ AKTIV'}"
    )

# ══════════════════════════════════════════════════════
# BOT STATE & POSITION MANAGEMENT
# ══════════════════════════════════════════════════════

BOT_PAUSED = False

STATE = {
    "init_capital": 0.0,
    "peak_capital": 0.0,
    "drawdown": 0.0,
    "wins": 0,
    "losses": 0,
    "total_win": 0.0,
    "total_loss": 0.0,
    "position": None,  # {symbol, entry, qty, sl, tp, trail_high, reason}
    "last_bar": {},    # {symbol: timestamp}
}

def portfolio_value() -> float:
    try:
        usdt = get_balance("USDT")
        val = usdt
        if STATE["position"]:
            p = STATE["position"]
            asset = p["symbol"].replace("USDT", "")
            price = get_price(p["symbol"])
            asset_bal = get_balance(asset)
            val += asset_bal * price
        return val
    except:
        return STATE["init_capital"]

def kelly_size() -> float:
    total = STATE["wins"] + STATE["losses"]
    if total < 10:
        return RISK_PCT / 100
    wr = STATE["wins"] / total
    avg_w = STATE["total_win"]  / max(STATE["wins"], 1)
    avg_l = STATE["total_loss"] / max(STATE["losses"], 1)
    b = avg_w / avg_l if avg_l > 0 else 1
    kelly = (b * wr - (1 - wr)) / b
    return max(0.01, min(0.05, kelly * 0.5))

def open_position(symbol: str, price: float, atr: float, reason: str):
    if STATE["position"]: return
    risk_pct = max(kelly_size(), RISK_PCT / 100)
    usdt_bal = get_balance("USDT")
    risk_amt = usdt_bal * risk_pct
    sl = price - atr * ATR_SL_MULT
    tp = price + atr * ATR_TP_MULT
    sl_dist = max(price - sl, price * 0.001)
    usdt_trade = risk_amt / (sl_dist / price)
    usdt_trade = min(usdt_trade, usdt_bal * 0.95)

    log.info(f"Opening BUY {symbol} @ {price:.2f} | SL:{sl:.2f} TP:{tp:.2f} | ${usdt_trade:.2f}")

    try:
        order = place_market_buy(symbol, usdt_trade)
        fill_price = float(order.get("fills", [{}])[0].get("price", price)) if order.get("fills") else price
        qty = float(order.get("executedQty", usdt_trade / price))
        STATE["position"] = {
            "symbol": symbol, "entry": fill_price,
            "qty": qty, "sl": sl, "tp": tp,
            "trail_high": fill_price, "reason": reason,
            "order_id": order.get("orderId", "?")
        }
        tg_send(
            f"🟢 <b>BUY {symbol}</b>\n\n"
            f"💵 Entry: <b>${fill_price:.2f}</b>\n"
            f"🔴 Stop-Loss: <b>${sl:.2f}</b> (-{(price-sl)/price*100:.1f}%)\n"
            f"🎯 Take-Profit: <b>${tp:.2f}</b> (+{(tp-price)/price*100:.1f}%)\n"
            f"📦 Menge: <b>{qty:.6f}</b>\n"
            f"💰 Invest: <b>${usdt_trade:.2f}</b>\n"
            f"📊 Signal: {reason}\n"
            f"⚖️ R:R = 1:{ATR_TP_MULT/ATR_SL_MULT:.1f}"
        )
    except Exception as e:
        log.error(f"Buy Fehler: {e}")
        tg_send(f"⚠️ Buy Fehler: {e}")

def close_position(price: float, reason: str):
    if not STATE["position"]: return
    p = STATE["position"]
    try:
        order = place_market_sell(p["symbol"], p["qty"])
        fill_price = float(order.get("fills", [{}])[0].get("price", price)) if order.get("fills") else price
        pnl = (fill_price - p["entry"]) * p["qty"]
        pnl_pct = (fill_price - p["entry"]) / p["entry"] * 100

        if pnl > 0:
            STATE["wins"]      += 1
            STATE["total_win"] += pnl
        else:
            STATE["losses"]     += 1
            STATE["total_loss"] += abs(pnl)

        emoji = "✅" if pnl > 0 else "❌"
        tg_send(
            f"{emoji} <b>SELL {p['symbol']}</b>\n\n"
            f"💵 Exit: <b>${fill_price:.2f}</b>\n"
            f"📊 P&L: <b>${pnl:+.2f} ({pnl_pct:+.1f}%)</b>\n"
            f"📋 Grund: {reason}\n"
            f"🏆 Wins: {STATE['wins']} | Losses: {STATE['losses']}"
        )
        STATE["position"] = None
    except Exception as e:
        log.error(f"Sell Fehler: {e}")
        tg_send(f"⚠️ Sell Fehler: {e}")

def close_all_positions(reason: str):
    if STATE["position"]:
        price = get_price(STATE["position"]["symbol"])
        close_position(price, reason)

def manage_trailing_stop(symbol: str):
    if not STATE["position"]: return
    if STATE["position"]["symbol"] != symbol: return
    p = STATE["position"]
    price = get_price(symbol)
    df = get_klines(symbol, TIMEFRAME, limit=20)
    atr = calc_atr(df)
    # Aktiviere Trailing erst ab 1.5×ATR Gewinn
    if price > p["entry"] + atr * 1.5:
        new_sl = price - atr * ATR_TRAIL_MULT
        if new_sl > p["sl"]:
            STATE["position"]["sl"] = new_sl
            log.info(f"Trailing Stop angepasst: {new_sl:.2f}")
    if price <= p["sl"]:
        close_position(price, "STOP-LOSS")
    elif price >= p["tp"]:
        close_position(price, "TAKE-PROFIT")

def check_drawdown() -> bool:
    val = portfolio_value()
    if val > STATE["peak_capital"]:
        STATE["peak_capital"] = val
    dd = (STATE["peak_capital"] - val) / STATE["peak_capital"]
    STATE["drawdown"] = dd
    if dd >= MAX_DRAWDOWN_PCT / 100:
        close_all_positions("NOTFALL-DRAWDOWN-STOP")
        tg_send(
            f"🚨 <b>NOTFALL-STOP!</b>\n"
            f"Drawdown {dd*100:.1f}% ≥ {MAX_DRAWDOWN_PCT}% Limit\n"
            f"Bot pausiert — /resume zum Fortfahren"
        )
        global BOT_PAUSED
        BOT_PAUSED = True
        return False
    return True

# ══════════════════════════════════════════════════════
# HAUPT BOT LOOP
# ══════════════════════════════════════════════════════

def run_bot():
    log.info("QUANT BOT v5 gestartet")
    # Init
    STATE["init_capital"]  = get_balance("USDT")
    STATE["peak_capital"]  = STATE["init_capital"]
    STATE["last_bar"]      = {sym: None for sym in ASSETS}

    tg_send(
        f"🚀 <b>QUANT BOT v5 gestartet!</b>\n\n"
        f"💰 Kapital: <b>${STATE['init_capital']:.2f} USDT</b>\n"
        f"📊 Assets: <b>{', '.join(ASSETS)}</b>\n"
        f"⏱ Timeframe: <b>{TIMEFRAME}</b>\n"
        f"⚙️ Strategie: <b>{STRATEGY.upper()}</b>\n"
        f"🎯 Risiko/Trade: <b>{RISK_PCT}%</b>\n"
        f"🛑 Max DD: <b>{MAX_DRAWDOWN_PCT}%</b>\n\n"
        f"Befehle: /status /pause /resume /close /help"
    )

    # Telegram Listener in separatem Thread
    Thread(target=tg_listen, daemon=True).start()

    last_status = time.time()

    while True:
        try:
            if BOT_PAUSED:
                time.sleep(10)
                continue

            # Drawdown Check
            if not check_drawdown():
                time.sleep(60)
                continue

            # Trailing Stop (läuft bei jedem Tick)
            for sym in ASSETS:
                manage_trailing_stop(sym)

            # Nur auf geschlossenem Bar handeln (kein Temporal Leak)
            for sym in ASSETS:
                df = get_klines(sym, TIMEFRAME, limit=200)
                last_ts = df["time"].iloc[-1]

                if STATE["last_bar"].get(sym) == last_ts:
                    continue  # Kein neuer Bar

                STATE["last_bar"][sym] = last_ts
                log.info(f"Neuer Bar: {sym} @ {last_ts}")

                # Signal berechnen (auf geschlossenen Bars)
                result = compute_signal(df)
                sig    = result["signal"]
                ind    = result["ind"]

                log.info(f"{sym}: Signal={sig} Score={result['score']} | {result['reason']}")

                # Nur ein Asset gleichzeitig (Korrelationsfilter)
                if sig == "LONG" and not STATE["position"]:
                    price = get_price(sym)
                    atr   = ind.get("atr", calc_atr(df))
                    open_position(sym, price, atr, result["reason"])

                elif sig == "SHORT" and STATE["position"] and STATE["position"]["symbol"] == sym:
                    price = get_price(sym)
                    close_position(price, "SIGNAL-EXIT")

            # Stündlicher Status
            if time.time() - last_status > 3600:
                send_status()
                last_status = time.time()

            time.sleep(CHECK_INTERVAL)

        except KeyboardInterrupt:
            log.info("Bot gestoppt")
            tg_send("⛔ Bot manuell gestoppt")
            break
        except Exception as e:
            log.error(f"Hauptloop Fehler: {e}")
            tg_send(f"⚠️ Bot Fehler: {e}")
            time.sleep(30)

if __name__ == "__main__":
    run_bot()
