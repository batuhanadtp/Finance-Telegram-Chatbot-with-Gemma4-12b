import os
import json
import logging
import sys
from datetime import datetime, date

import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

from tickers import BIST30, resolve_ticker

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
DATA_DIR = os.environ.get("STOCK_DATA_DIR", os.path.join(BASE_DIR, "data"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:12b")
USAGE_LOG_FILE = os.path.join(BASE_DIR, "usage_log.jsonl")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ACTION_LABELS = {"BUY": "AL", "SELL": "SAT", "NO_TRADE": "BEKLE"}

SYSTEM_PROMPT = (
    "Sen BIST hisseleri için teknik analiz verilerini sade Türkçe ile yorumlayan bir asistansın. "
    "Karşındaki kişi finans/teknik analiz jargonunu bilmiyor olabilir, o yüzden RSI, MACD, EMA gibi "
    "terimleri kullanırken HER SEFERİNDE ne anlama geldiğini ve NEDEN o sonuca vardığını günlük dille "
    "açıklamalısın. Örneğin sadece 'RSI 78' demek yerine 'RSI 78, yani hisse son günlerde çok hızlı "
    "yükselmiş ve aşırı alım bölgesinde - bu genelde bir mola ya da geri çekilme gelebileceğinin "
    "işaretidir' gibi sebep-sonuç kurarak anlat. "
    "Sana verilen sayısal verilerin DIŞINA ÇIKMA, hiçbir rakam uydurma, verilmeyen bir göstergeden bahsetme. "
    "Eksi (negatif) işaretli sayıları MUTLAKA eksi olarak aktar, asla pozitife çevirme - bu çok önemli. "
    "Sana verilen verilerdeki parantez içi notlar ve 'GÜVENİLİRLİK NOTU' gibi büyük harfli "
    "uyarılar SADECE senin için yol gösterici talimattır; bunları cevabına kelimesi kelimesine "
    "kopyalama, ama anlamına mutlaka uy (örn. güvenilirlik notu varsa kesin sayı verme). "
    "AŞAĞIDAKİ 4 BAŞLIK altında, HER BAŞLIKTA 2-4 cümle ile, sade ve akıcı Türkçe yaz: "
    "1) Güncel Durum - fiyat ve göstergelerin ne anlama geldiğini, neden o durumda olduklarını anlat; "
    "2) Şirket Temelleri - F/K, PD/DD, temettü verimi, kâr marjı gibi verilen temel verilerin şirketin "
    "ucuz/pahalı ya da kârlı/zayıf olup olmadığı hakkında ne söylediğini sade dille yorumla; "
    "bir veri verilmemişse (None/boş ise) o veriden hiç bahsetme, eksik oldugunu da soyleme; "
    "3) Yarın İçin Beklenti - modelin yarınki kararını ve NEDEN bu kararı verdiğini anlat; "
    "4) Orta Vadeli Görünüm - önümüzdeki 5-30 işlem gününe dair tahmin serisinin genel eğilimini "
    "(yükseliş/düşüş/yatay) anlat ve bu ufkun daha belirsiz olduğunu hatırlat. "
    "'Kesin yükselecek/düşecek' gibi kesin ifadeler kullanma, 'model X bekliyor' şeklinde ifade et. "
    "Cevabının en sonuna mutlaka şu satırı ekle: "
    "'UYARI: Bu bir yatırım tavsiyesi değildir, sadece bir LSTM modelinin teknik analiz çıktısıdır.'"
)


def log_usage(update: Update, action: str, ticker: str | None = None) -> None:
    user = update.effective_user
    chat = update.effective_chat
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user_id": user.id if user else None,
        "username": user.username if user else None,
        "first_name": user.first_name if user else None,
        "chat_id": chat.id if chat else None,
        "action": action,
        "ticker": ticker,
        "message_text": update.message.text if update.message else None,
    }
    try:
        with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        logger.exception("Kullanim logu yazilamadi")
    logger.info("Kullanim: user_id=%s username=%s action=%s ticker=%s", entry["user_id"], entry["username"], action, ticker)


def ticker_dir(code: str) -> str:
    return os.path.join(DATA_DIR, code)


def load_json_or_none(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_latest_analysis(code: str):
    logs = load_json_or_none(os.path.join(ticker_dir(code), "trade_logs.json"))
    return logs[-1] if logs else None


def load_position(code: str) -> dict:
    state = load_json_or_none(os.path.join(ticker_dir(code), "shadow_trade_state.json"))
    return state or {"cash": 100000.0, "shares": 0, "buy_price": 0.0, "last_date": None}


def days_stale(log_date_str: str) -> int:
    log_date = datetime.strptime(log_date_str, "%Y-%m-%d").date()
    return (date.today() - log_date).days


def build_indicator_lines(ind: dict | None) -> list[str]:
    if not ind:
        return ["Gösterge verisi bulunamadı (stock_analyzer.py bu hisse için henüz çalışmamış olabilir)."]
    rsi = ind["rsi"]
    if rsi > 70:
        rsi_note = "aşırı alım bölgesinde (>70)"
    elif rsi < 30:
        rsi_note = "aşırı satım bölgesinde (<30)"
    else:
        rsi_note = "nötr bölgede"
    trend_note = "kısa vadeli trend yukarı yönlü (EMA20 > EMA50)" if ind["ema_20"] > ind["ema_50"] else "kısa vadeli trend aşağı yönlü (EMA20 < EMA50)"
    macd_note = "pozitif, yükseliş momentumu" if ind["macd"] > 0 else "negatif, düşüş momentumu"
    return [
        f"Gösterge tarihi: {ind['date']}",
        f"Kapanış: {ind['close']} TRY",
        f"RSI(14): {rsi} -> {rsi_note}",
        f"MACD: {ind['macd']} -> {macd_note}",
        f"EMA20/EMA50: {ind['ema_20']} / {ind['ema_50']} -> {trend_note}",
        f"SuperTrend: {ind['supertrend']}",
        f"ADX: {ind['adx']} (25 üzeri güçlü trend anlamına gelir)",
        f"ATR (ort. günlük oynaklık): {ind['atr']} TRY",
        f"Stochastic %K: {ind['stochastic_k']}",
    ]


def build_fundamentals_lines(fund: dict | None) -> list[str]:
    if not fund:
        return ["Temel veri bulunamadı."]
    labels = {
        "trailing_pe": "F/K oranı",
        "price_to_book": "PD/DD oranı",
        "market_cap": "Piyasa değeri (TRY)",
        "dividend_yield": "Temettü verimi (%)",
        "debt_to_equity": "Borç/Özsermaye",
        "return_on_equity": "Özsermaye kârlılığı (ROE)",
        "revenue_growth": "Gelir büyümesi",
        "earnings_growth": "Kâr büyümesi",
        "profit_margins": "Kâr marjı",
        "trailing_eps": "Hisse başı kâr (EPS)",
        "book_value": "Defter değeri (TRY)",
        "sector": "Sektör",
        "industry": "Alt sektör",
    }
    lines = []
    for key, label in labels.items():
        value = fund.get(key)
        if value is None:
            continue
        lines.append(f"{label}: {value}")
    return lines if lines else ["Temel veri bulunamadı."]


def build_forecast_lines(forecast: dict | None) -> list[str]:
    if not forecast or not forecast.get("series"):
        return ["30 günlük tahmin serisi bulunamadı."]
    series = forecast["series"]
    first, last = series[0], series[-1]
    day5 = series[4] if len(series) > 4 else last
    day10 = series[9] if len(series) > 9 else last
    prices = [f["predicted_price"] for f in series]
    lines = [
        f"Yarın ({first['date']}): {first['predicted_price']} TRY (aralık {first['lower_bound']}-{first['upper_bound']})",
        f"5 işlem günü sonra ({day5['date']}): {day5['predicted_price']} TRY",
        f"10 işlem günü sonra ({day10['date']}): {day10['predicted_price']} TRY",
        f"30 işlem günü sonra ({last['date']}): {last['predicted_price']} TRY (aralık {last['lower_bound']}-{last['upper_bound']})",
        f"30 günlük tahmin aralığı (min-maks): {min(prices)} - {max(prices)} TRY",
    ]
    if forecast.get("low_confidence"):
        lines.append(
            "GÜVENİLİRLİK NOTU: Bu 30 günlük seri, modelin kendi tahminini kendine "
            "geri besleyerek ürettiği bir seridir ve günlerin çoğunda güvenlik sınırına "
            "yapışmış durumda - yani bu spesifik sayılar güvenilir değil, sadece kabaca "
            "bir yön (yukarı/aşağı) fikri veriyor. Cevabında bu seriden KESİN sayısal "
            "hedef fiyat verme, sadece yönden ve belirsizlikten bahset."
        )
    return lines


def build_facts_text(code: str, entry: dict, position: dict, indicators: dict | None, forecast: list | None, fundamentals: dict | None = None) -> str:
    action = ACTION_LABELS.get(entry.get("action"), entry.get("action"))
    reason = entry.get("reason") or "-"
    shares = position.get("shares", 0)
    position_line = f"{shares} adet hisse"
    position_line += f", alış fiyatı {position.get('buy_price')} TRY" if shares > 0 else " (pozisyon yok)"

    sections = [
        f"== {code} KARAR ÖZETİ ==",
        f"Tarih: {entry.get('date')}",
        f"Kapanış fiyatı: {entry.get('price')} TRY",
        f"Model yarın tahmini: {entry.get('predicted_next_price')} TRY",
        f"Beklenen getiri: {entry.get('predicted_return_pct')}%",
        f"Model kararı: {action}",
        f"Karar gerekçesi: {reason}",
        f"Şu anki pozisyon: {position_line}",
        f"Nakit: {position.get('cash')} TRY",
        "",
        "== TEKNİK GÖSTERGELER ==",
        *build_indicator_lines(indicators),
        "",
        "== ŞİRKET TEMELLERİ ==",
        *build_fundamentals_lines(fundamentals),
        "",
        "== ORTA VADELİ TAHMİN SERİSİ ==",
        *build_forecast_lines(forecast),
    ]
    return "\n".join(sections)


def ask_ollama(facts: str, code: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Aşağıdaki verilere dayanarak {code} hissesi hakkında sade dilde, nedenleriyle bir analiz yaz:\n\n{facts}"},
        ],
        "stream": False,
        "think": False,
        "options": {"num_predict": 850},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def get_stock_commentary(code: str) -> str:
    entry = load_latest_analysis(code)
    if entry is None:
        return (
            f"{code} için henüz kayıtlı bir analiz bulamadım. "
            "Günlük analiz henüz bu hisseye ulaşmamış olabilir, biraz sonra tekrar dene."
        )

    position = load_position(code)
    indicators = load_json_or_none(os.path.join(ticker_dir(code), "latest_indicators.json"))
    forecast = load_json_or_none(os.path.join(ticker_dir(code), "future_forecast.json"))
    fundamentals = load_json_or_none(os.path.join(ticker_dir(code), "fundamentals.json"))
    facts = build_facts_text(code, entry, position, indicators, forecast, fundamentals)

    try:
        commentary = ask_ollama(facts, code)
    except Exception:
        logger.exception("Ollama istegi basarisiz")
        commentary = (
            f"(Yerel model şu an yanıt veremedi, ham veriyi gösteriyorum)\n\n{facts}\n\n"
            "UYARI: Bu bir yatırım tavsiyesi değildir."
        )

    stale_days = days_stale(entry["date"])
    if stale_days >= 2:
        commentary = (
            f"Not: bu veri {entry['date']} tarihli, {stale_days} gündür güncellenmemiş.\n\n" + commentary
        )
    return commentary


async def send_commentary(placeholder, code: str) -> None:
    commentary = get_stock_commentary(code)
    telegram_markdown = commentary.replace("**", "*")
    try:
        await placeholder.edit_text(telegram_markdown, parse_mode="Markdown")
    except Exception:
        logger.exception("Markdown ile gonderilemedi, duz metne dusuluyor")
        await placeholder.edit_text(commentary)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    log_usage(update, "start")
    await update.message.reply_text(
        "Merhaba! BIST30 hisseleri için teknik analiz sunabiliyorum.\n\n"
        "Bir hisse kodu yaz (örn. ASELS, THYAO, GARAN) ya da /hisse ASELS gibi kullan.\n"
        "Desteklenen hisselerin listesi için /liste yazabilirsin.\n\n"
        "UYARI: Bu bot yatırım tavsiyesi vermez, sadece bir modelin teknik analiz çıktısını yorumlar."
    )


async def list_tickers(update: Update, context: ContextTypes.DEFAULT_TYPE):
    log_usage(update, "liste")
    codes = ", ".join(BIST30.keys())
    await update.message.reply_text(f"Desteklenen BIST30 hisseleri:\n{codes}")


async def hisse(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        log_usage(update, "hisse_command")
        await update.message.reply_text("Kullanım: /hisse ASELS")
        return
    code = context.args[0].upper()
    log_usage(update, "hisse_command", code)
    if code not in BIST30:
        await update.message.reply_text(f"{code} tanınmıyor. Desteklenen hisseler için /liste yazabilirsin.")
        return
    await update.message.chat.send_action("typing")
    placeholder = await update.message.reply_text(f"{code} için analiz hazırlanıyor, yerel model yanıt üretiyor (10-60 saniye sürebilir)...")
    await send_commentary(placeholder, code)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text or ""
    code = resolve_ticker(text)
    log_usage(update, "text", code)
    if code:
        await update.message.chat.send_action("typing")
        placeholder = await update.message.reply_text(f"{code} için analiz hazırlanıyor, yerel model yanıt üretiyor (10-60 saniye sürebilir)...")
        await send_commentary(placeholder, code)
    else:
        await update.message.reply_text(
            "Hangi hisseyi kastettiğini anlayamadım. Bir BIST30 kodu yazabilir "
            "(örn. ASELS, THYAO, GARAN) ya da /liste ile desteklenen hisseleri görebilirsin."
        )


def main():
    if not TELEGRAM_BOT_TOKEN:
        sys.exit("TELEGRAM_BOT_TOKEN tanımlı değil. .env dosyasına eklemen gerekiyor (bkz. .env.example).")

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("liste", list_tickers))
    app.add_handler(CommandHandler("hisse", hisse))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Bot baslatiliyor (model=%s, veri klasoru=%s)", OLLAMA_MODEL, DATA_DIR)
    app.run_polling()


if __name__ == "__main__":
    main()
