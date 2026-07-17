"""
ORDER FLOW — Bybit Rule-Based Signal Bot (Telegram)
=====================================================
ADVISORY ONLY. Читает публичные данные Bybit (spot klines/tickers), считает
прозрачный правило-based сигнал (EMA/RSI/ATR/объём/структура) и присылает его
текстом в Telegram. Бот НЕ хранит и не использует API-ключи Bybit, НЕ открывает
и не закрывает позиции, НЕ управляет реальными деньгами. Это ровно "advisory"
режим из вашего system-prompt документа: risk-engine — детерминированный код,
LLM в цепочке не используется вовсе (числа не могут "показаться" моделью).

Почему нет auto-режима (реальное исполнение ордеров):
Это отдельный, гораздо более рискованный класс системы — баг в правилах или в
коде там может напрямую стоить реальных денег без человека в цикле. Если вам
всё же нужен auto-режим — его стоит собирать отдельно, поверх уже
протестированного advisory-бота, с реальными API-ключами, testnet-обкаткой
и ручным подтверждением каждой сделки на первых порах — как и написано в
вашем же документе (staged rollout).

Установка (локально):
    pip install -r requirements.txt
    export TELEGRAM_BOT_TOKEN="ваш_токен_от_BotFather"   # или впишите ниже
    python bybit_signal_bot.py

Деплой на Render (бесплатный тариф):
    Render усыпляет бесплатный Web Service после 15 минут без HTTP-запросов,
    а бот сам HTTP-запросы не принимает (он ходит наружу к Telegram, а не
    наоборот) — поэтому ниже поднят крошечный HTTP-сервер на порту $PORT
    просто чтобы Render видел "живой" веб-сервис. Сам по себе он НЕ помешает
    боту засыпать — снаружи нужно пинговать этот адрес каждые ~10 минут,
    например бесплатным UptimeRobot (см. README).

Команды бота:
    /start           — выбор пары кнопками
    /signal BTCUSDT  — текстовый сигнал по паре (по умолчанию BTCUSDT)
    /json BTCUSDT    — тот же сигнал в машиночитаемом JSON (для других ботов/систем)
"""

import os
import json
import logging
import threading
import requests
from http.server import BaseHTTPRequestHandler, HTTPServer

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes

# ──────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "ВСТАВЬТЕ_СЮДА_ТОКЕН_ОТ_BOTFATHER")
PORT = int(os.environ.get("PORT", 10000))  # Render передаёт свой порт через $PORT

BYBIT_HOSTS = ["https://api.bybit.com", "https://api.bytick.com"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
DECIMALS = {"BTCUSDT": 1, "ETHUSDT": 2, "SOLUSDT": 3, "XRPUSDT": 4}
DEFAULT_LEVERAGE_FOR_CALC = 5  # только для калькулятора ликвидации, не рекомендация

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bybit-signal-bot")


# ──────────────────────────────────────────────────────────────────────────
# BYBIT HTTP — обычный requests с сервера. Браузерный CORS тут ни при чём:
# это ограничение исключительно для JS-кода внутри браузера, а не для Python.
# ──────────────────────────────────────────────────────────────────────────
def bybit_get(path, params):
    last_err = None
    for host in BYBIT_HOSTS:
        try:
            r = requests.get(host + path, params=params, timeout=8)
            r.raise_for_status()
            data = r.json()
            if data.get("retCode") not in (0, None):
                raise RuntimeError(f"Bybit retCode {data.get('retCode')}: {data.get('retMsg')}")
            return data
        except Exception as e:  # noqa: BLE001 — хотим точный текст ошибки пользователю
            last_err = e
            log.warning("Bybit host %s failed: %s", host, e)
    raise last_err


def get_klines(symbol, interval="15", limit=100):
    data = bybit_get("/v5/market/kline", {
        "category": "spot", "symbol": symbol, "interval": interval, "limit": limit
    })
    rows = list(reversed(data["result"]["list"]))
    return [
        {
            "time": int(r[0]), "open": float(r[1]), "high": float(r[2]),
            "low": float(r[3]), "close": float(r[4]), "volume": float(r[5]),
        }
        for r in rows
    ]


def get_funding_pct(symbol):
    try:
        data = bybit_get("/v5/market/tickers", {"category": "linear", "symbol": symbol})
        item = data["result"]["list"][0]
        return float(item["fundingRate"]) * 100
    except Exception:
        return None  # некритично — просто не покажем строку с фандингом


# ──────────────────────────────────────────────────────────────────────────
# INDICATOR ENGINE — прямой перенос логики с сайта (тот же расчёт, тот же
# порог >=3 из 5 условий, та же классификация риска по ATR)
# ──────────────────────────────────────────────────────────────────────────
def ema_series(values, period):
    k = 2 / (period + 1)
    e = values[0]
    out = [e]
    for v in values[1:]:
        e = v * k + e * (1 - k)
        out.append(e)
    return out


def rsi(closes, period=14):
    if len(closes) < period + 1:
        return None
    gains = losses = 0.0
    for i in range(1, period + 1):
        diff = closes[i] - closes[i - 1]
        gains += max(diff, 0)
        losses += max(-diff, 0)
    avg_gain, avg_loss = gains / period, losses / period
    for i in range(period + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gain, loss = max(diff, 0), max(-diff, 0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss == 0:
        return 100.0
    return 100 - (100 / (1 + avg_gain / avg_loss))


def atr(candles, period=14):
    trs = []
    for i in range(1, len(candles)):
        c, p = candles[i], candles[i - 1]
        trs.append(max(c["high"] - c["low"], abs(c["high"] - p["close"]), abs(c["low"] - p["close"])))
    tail = trs[-period:]
    return sum(tail) / len(tail)


def swing_levels(candles, lookback=20):
    window = candles[-(lookback + 3):-3]
    return max(c["high"] for c in window), min(c["low"] for c in window)


def volume_confirm(candles):
    prior = candles[-21:-1]
    if not prior:
        return False
    avg_vol = sum(c["volume"] for c in prior) / len(prior)
    return avg_vol > 0 and candles[-1]["volume"] > avg_vol * 1.2


def engulfing(candles):
    if len(candles) < 2:
        return False, False
    p, c = candles[-2], candles[-1]
    bull = p["close"] < p["open"] and c["close"] > c["open"] and c["close"] >= p["open"] and c["open"] <= p["close"]
    bear = p["close"] > p["open"] and c["close"] < c["open"] and c["open"] >= p["close"] and c["close"] <= p["open"]
    return bull, bear


def compute_signal(candles):
    if len(candles) < 24:
        return {"dir": "flat", "insufficient": True}

    closes = [c["close"] for c in candles]
    e9, e21 = ema_series(closes, 9)[-1], ema_series(closes, 21)[-1]
    r = rsi(closes, 14)
    a = atr(candles, 14)
    last_close = closes[-1]
    swing_high, swing_low = swing_levels(candles, 20)
    vol_ok = volume_confirm(candles)
    bull_e, bear_e = engulfing(candles)
    bos_up, bos_down = last_close > swing_high, last_close < swing_low
    trending = (swing_high - swing_low) >= a * 2

    long_c = [
        ("EMA9 выше EMA21 (тренд вверх)", e9 > e21),
        ("Цена выше EMA21", last_close > e21),
        ("RSI(14) в зоне 50-70", r is not None and 50 < r < 70),
        ("Объём подтверждает движение (VSA)", vol_ok),
        ("Пробит локальный swing high (BOS)", bos_up),
    ]
    short_c = [
        ("EMA9 ниже EMA21 (тренд вниз)", e9 < e21),
        ("Цена ниже EMA21", last_close < e21),
        ("RSI(14) в зоне 30-50", r is not None and 30 < r < 50),
        ("Объём подтверждает движение (VSA)", vol_ok),
        ("Пробит локальный swing low (BOS)", bos_down),
    ]
    long_score = sum(p for _, p in long_c)
    short_score = sum(p for _, p in short_c)

    if long_score >= 3 and long_score > short_score:
        direction, conditions, score = "long", long_c, long_score
    elif short_score >= 3 and short_score > long_score:
        direction, conditions, score = "short", short_c, short_score
    else:
        direction = "flat"
        conditions = long_c if long_score >= short_score else short_c
        score = max(long_score, short_score)

    confidence = min(95, round(score / 5 * 100))
    vol_atr_pct = (a / last_close) * 100
    risk = "high" if vol_atr_pct > 1.3 else "med" if vol_atr_pct > 0.6 else "low"

    entry = last_close
    sl = tp1 = tp2 = None
    if direction == "long":
        sl, tp1, tp2 = entry - 1.5 * a, entry + 2 * a, entry + 3 * a
    elif direction == "short":
        sl, tp1, tp2 = entry + 1.5 * a, entry - 2 * a, entry - 3 * a

    return {
        "dir": direction, "insufficient": False, "conditions": conditions, "score": score,
        "confidence": confidence, "risk": risk, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2,
        "atr": a, "rsi": r,
    }


def liquidation_prices(entry, leverage, mmr=0.005):
    """Упрощённая формула изолированной маржи, без комиссий — как на сайте.
    Это КАЛЬКУЛЯТОР, не рекомендация плеча. Реальная ликвидация на Bybit
    зависит от margin tier и режима позиции — сверяйтесь с калькулятором биржи."""
    liq_long = entry * (1 - 1 / leverage + mmr)
    liq_short = entry * (1 + 1 / leverage - mmr)
    return liq_long, liq_short


# ──────────────────────────────────────────────────────────────────────────
# FORMATTING
# ──────────────────────────────────────────────────────────────────────────
DIR_LABEL = {"long": "LONG \U0001F7E2", "short": "SHORT \U0001F534", "flat": "OUT OF MARKET \u26AA"}


def fmt(v, symbol):
    if v is None:
        return "—"
    d = DECIMALS.get(symbol, 2)
    return f"{v:,.{d}f}"


def format_signal_message(symbol, sig, funding, leverage=DEFAULT_LEVERAGE_FOR_CALC):
    if sig["insufficient"]:
        return f"⚠️ {symbol}: недостаточно свечей для расчёта. Попробуйте через минуту."

    lines = [f"*{symbol}* — {DIR_LABEL[sig['dir']]}", f"Сила сигнала (правила): *{sig['confidence']}%*", ""]
    for name, passed in sig["conditions"]:
        lines.append(f"{'✅' if passed else '❌'} {name}")
    lines += [
        "",
        f"Вход: `{fmt(sig['entry'], symbol)}`",
        f"Stop-Loss: `{fmt(sig['sl'], symbol)}`",
        f"Take-Profit 1/2: `{fmt(sig['tp1'], symbol)}` / `{fmt(sig['tp2'], symbol)}`",
        f"Риск (по ATR): *{sig['risk'].upper()}*",
    ]
    if funding is not None:
        lines.append(f"Ставка финансирования: {funding:+.4f}% / 8ч")

    if sig["dir"] != "flat" and sig["entry"]:
        liq_l, liq_s = liquidation_prices(sig["entry"], leverage)
        lines += [
            "",
            f"📐 Калькулятор плеча {leverage}× (НЕ рекомендация плеча):",
            f"  Ликвидация Long: `{fmt(liq_l, symbol)}`",
            f"  Ликвидация Short: `{fmt(liq_s, symbol)}`",
        ]

    lines += [
        "",
        "_Простая правило-based эвристика \\(EMA/RSI/ATR/объём/структура\\) поверх реальных цен Bybit\\."
        " Не прогноз и не финансовая рекомендация\\. Бот ничего не покупает и не продаёт сам\\._",
    ]
    return "\n".join(lines)


def format_signal_json(symbol, sig, funding, leverage=DEFAULT_LEVERAGE_FOR_CALC):
    """Машиночитаемый вывод для других ботов/систем — сознательно БЕЗ полей
    исполнения ордера (никаких qty/marginrequired/autoexecute=true)."""
    return json.dumps({
        "symbol": symbol,
        "action": sig["dir"] if sig["dir"] != "flat" else "hold",
        "signalstrength": sig.get("score", 0),
        "confidencepercent": sig.get("confidence", 0),
        "entry": sig.get("entry"),
        "stoploss": sig.get("sl"),
        "takeprofit": [sig.get("tp1"), sig.get("tp2")],
        "risklevel": sig.get("risk"),
        "fundingratepct": funding,
        "leverageshownforcalc": leverage,
        "mode": "advisory",
        "autoexecute": False,
        "note": "rule-based heuristic on real Bybit data; not financial advice; bot places no orders",
    }, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────────────────────────────────
# TELEGRAM HANDLERS
# ──────────────────────────────────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = [[InlineKeyboardButton(s.replace("USDT", "/USDT"), callback_data=s)] for s in SYMBOLS]
    await update.message.reply_text(
        "ORDER FLOW — правило-based сигналы по публичным данным Bybit.\n"
        "Только чтение, без автоторговли. Выберите пару:",
        reply_markup=InlineKeyboardMarkup(kb),
    )


async def on_pair_chosen(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    symbol = query.data
    await query.answer()
    await send_signal(query.message.chat_id, symbol, context)


async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    symbol = context.args[0].upper() if context.args else "BTCUSDT"
    if symbol not in SYMBOLS:
        await update.message.reply_text(f"Доступные пары: {', '.join(SYMBOLS)}")
        return
    await send_signal(update.effective_chat.id, symbol, context)


async def cmd_json(update: Update, context: ContextTypes.DEFAULT_TYPE):
    symbol = context.args[0].upper() if context.args else "BTCUSDT"
    if symbol not in SYMBOLS:
        await update.message.reply_text(f"Доступные пары: {', '.join(SYMBOLS)}")
        return
    try:
        candles = get_klines(symbol)
        sig = compute_signal(candles)
        funding = get_funding_pct(symbol)
        payload = format_signal_json(symbol, sig, funding)
        await update.message.reply_text(f"```\n{payload}\n```", parse_mode="MarkdownV2")
    except Exception as e:  # noqa: BLE001
        await update.message.reply_text(f"❌ Не удалось получить данные с Bybit: {e}")


async def send_signal(chat_id, symbol, context):
    try:
        candles = get_klines(symbol)
        sig = compute_signal(candles)
        funding = get_funding_pct(symbol)
        text = format_signal_message(symbol, sig, funding)
        await context.bot.send_message(chat_id, text, parse_mode="Markdown")
    except Exception as e:  # noqa: BLE001
        log.exception("signal failed for %s", symbol)
        await context.bot.send_message(
            chat_id,
            "❌ Не удалось получить данные с Bybit: "
            f"`{e}`\n\nЭтот бот стучится в Bybit напрямую с сервера (не из браузера), "
            "так что если ошибка повторяется — дело либо в самом Bybit (редко), "
            "либо в сети/антивирусе именно на этой машине, либо в блокировке региона хостинга.",
            parse_mode="Markdown",
        )


def main():
    if "ВСТАВЬТЕ_СЮДА" in BOT_TOKEN:
        raise SystemExit(
            "Укажите токен бота: переменная окружения TELEGRAM_BOT_TOKEN "
            "или впишите его прямо в BOT_TOKEN в начале файла."
        )
    _start_keepalive_server()
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("json", cmd_json))
    app.add_handler(CallbackQueryHandler(on_pair_chosen))
    log.info("Bot started, polling…")
    app.run_polling()


class _KeepAliveHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"ORDER FLOW bot is running. Ping this URL every ~10 min (e.g. via UptimeRobot) to keep Render's free tier awake.")

    def log_message(self, fmt, *args):
        pass  # не засоряем логи бота служебными пингами


def _start_keepalive_server():
    """Крошечный HTTP-сервер только для того, чтобы Render видел рабочий
    Web Service. Сам он не мешает боту засыпать — пинговать извне (см. README)."""
    def run():
        HTTPServer(("0.0.0.0", PORT), _KeepAliveHandler).serve_forever()
    threading.Thread(target=run, daemon=True).start()
    log.info("Keep-alive HTTP server listening on port %s", PORT)


if __name__ == "__main__":
    main()
