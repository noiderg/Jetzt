# ══════════════════════════════════════════════════════
# QUANT BOT v5 — Konfiguration
# Trage hier deine Keys ein
# ══════════════════════════════════════════════════════

# ── Binance API ──
# Testnet: https://testnet.binance.vision
# Live:    https://www.binance.com/de/my/settings/api-management
BINANCE_API_KEY = "DEIN_BINANCE_API_KEY"
BINANCE_SECRET  = "DEIN_BINANCE_SECRET"
USE_TESTNET     = True   # True = Testnet (Paper Trading), False = Live

# ── Telegram ──
# 1. Schreibe @BotFather auf Telegram → /newbot → Token kopieren
# 2. Schreibe deinem Bot eine Nachricht
# 3. Öffne: https://api.telegram.org/bot<TOKEN>/getUpdates → chat id kopieren
TELEGRAM_TOKEN   = "8517622201:AAEYpFgrcgRAAZM63aATFBcD3S_AYXIcp9A"
TELEGRAM_CHAT_ID = "8420533750"

# ── Trading Assets ──
ASSETS    = ["BTCUSDT", "ETHUSDT"]  # Welche Coins gehandelt werden
TIMEFRAME = "5m"                    # 1m, 5m, 15m, 1h, 4h

# ── Strategie ──
STRATEGY         = "hybrid"   # hybrid | trend | mean
SCORE_THRESHOLD  = 7.0        # Mindest-Score für Einstieg (höher = weniger Trades)

# ── Risk Management ──
RISK_PCT         = 2.0        # Risiko pro Trade in % des Kapitals
ATR_SL_MULT      = 2.0        # Stop-Loss Distanz = ATR × Multiplikator
ATR_TP_MULT      = 4.0        # Take-Profit Distanz = ATR × Multiplikator
ATR_TRAIL_MULT   = 1.5        # Trailing Stop = ATR × Multiplikator
MAX_DRAWDOWN_PCT = 15.0       # Notfall-Stop bei X% Drawdown

# ── Bot Einstellungen ──
CHECK_INTERVAL = 30           # Sekunden zwischen Checks (30 = empfohlen)
