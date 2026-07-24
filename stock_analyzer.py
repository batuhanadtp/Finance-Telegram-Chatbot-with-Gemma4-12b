"""
BIST30 hisseleri icin bagimsiz analiz scripti.

thyao_analyzer.py'nin genellestirilmis hali: her hisse icin ayri bir LSTM
modeli egitir/gunceller, gostergeleri ve 30 gunluk tahmini hesaplar, kendi
klasorune (data/<KOD>/) yazar. THYAO-ShadowTrade-Bot-master projesine dokunmaz.

Kullanim:
  python stock_analyzer.py            -> BIST30'daki tum hisseleri sirayla isler
  python stock_analyzer.py ASELS      -> sadece ASELS'i isler
"""
import os
import sys
import json
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.regularizers import l2

from tickers import BIST30

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

SEQ_LENGTH = 30
FEATURES = ["Close", "EMA_50", "RSI", "MACD", "Stochastic_K", "ATR", "ADX", "OBV"]

STOP_LOSS_PCT = 2.0
TAKE_PROFIT_PCT = 4.0
BUY_SIGNAL_PCT = 1.5


# ============= TEKNIK INDIKATOR FONKSIYONLARI =============
def calculate_ema(data, period):
    return data.ewm(span=period, adjust=False).mean()


def calculate_supertrend(high, low, close, period=10, multiplier=3.0):
    hl_avg = (high + low) / 2
    basic_ub = hl_avg + multiplier * (high - low).rolling(window=period).std()
    basic_lb = hl_avg - multiplier * (high - low).rolling(window=period).std()
    basic_ub, basic_lb = basic_ub.bfill(), basic_lb.bfill()

    final_ub, final_lb = basic_ub.copy(), basic_lb.copy()
    for i in range(1, len(close)):
        if basic_ub.iloc[i] >= final_ub.iloc[i - 1] or close.iloc[i - 1] < final_ub.iloc[i - 1]:
            final_ub.iloc[i] = basic_ub.iloc[i]
        if basic_lb.iloc[i] <= final_lb.iloc[i - 1] or close.iloc[i - 1] > final_lb.iloc[i - 1]:
            final_lb.iloc[i] = basic_lb.iloc[i]

    supertrend = pd.Series(index=close.index, dtype=float)
    for i in range(len(close)):
        supertrend.iloc[i] = final_ub.iloc[i] if close.iloc[i] <= final_ub.iloc[i] else final_lb.iloc[i]
    return supertrend


def calculate_macd(data, fast=12, slow=26):
    return data.ewm(span=fast, adjust=False).mean() - data.ewm(span=slow, adjust=False).mean()


def calculate_stochastic(high, low, close, k_period=14):
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low)


def calculate_atr(high, low, close, period=14):
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def calculate_obv(close, volume):
    obv = np.zeros(len(close))
    obv[0] = volume.iloc[0] if volume.iloc[0] > 0 else 0
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i - 1]:
            obv[i] = obv[i - 1] + volume.iloc[i]
        elif close.iloc[i] < close.iloc[i - 1]:
            obv[i] = obv[i - 1] - volume.iloc[i]
        else:
            obv[i] = obv[i - 1]
    return pd.Series(obv, index=close.index)


def calculate_adx(high, low, close, period=14):
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.rolling(window=period).mean()


def calculate_rsi(data, period=14):
    delta = data.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    return 100 - (100 / (1 + gain / loss))


def round_to_market_tick(price):
    tick = 0.01 if price < 20 else 0.05 if price < 50 else 0.10 if price < 100 else 0.25
    return round(round(price / tick) * tick, 2)


def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length][0])
    return np.array(X), np.array(y)


def build_model(num_features):
    model = Sequential([
        LSTM(64, activation="relu", return_sequences=True, input_shape=(SEQ_LENGTH, num_features), kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.25),
        LSTM(48, activation="relu", return_sequences=True, kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.25),
        LSTM(32, activation="relu", return_sequences=False, kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.25),
        Dense(24, activation="relu", kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.15),
        Dense(12, activation="relu", kernel_regularizer=l2(0.001)),
        Dropout(0.15),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
    return model


def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def analyze_ticker(code: str):
    ticker = f"{code}.IS"
    ticker_dir = os.path.join(DATA_DIR, code)
    os.makedirs(ticker_dir, exist_ok=True)

    model_weights_file = os.path.join(MODELS_DIR, f"{code}_model.weights.h5")
    state_file = os.path.join(ticker_dir, "shadow_trade_state.json")
    trade_log_json = os.path.join(ticker_dir, "trade_logs.json")
    indicators_file = os.path.join(ticker_dir, "latest_indicators.json")
    forecast_file = os.path.join(ticker_dir, "future_forecast.json")
    fundamentals_file = os.path.join(ticker_dir, "fundamentals.json")

    print(f"[{code}] Veri indiriliyor...")
    veri = yf.download(ticker, period="5y", interval="1d", progress=False)
    if veri.empty or len(veri) < SEQ_LENGTH + 60:
        print(f"[{code}] Yetersiz veri, atlaniyor.")
        return
    if isinstance(veri.columns, pd.MultiIndex):
        veri.columns = veri.columns.get_level_values(0)
    veri = veri[veri.index.dayofweek < 5].dropna()

    today_str = veri.index[-1].strftime("%Y-%m-%d")
    state = load_json(state_file, {"cash": 100000.0, "shares": 0, "buy_price": 0.0, "last_date": None})
    if state.get("last_date") == today_str:
        print(f"[{code}] {today_str} icin karar zaten alinmis, atlaniyor "
              f"(ayni gun icinde tekrar calistirmak veriler arasinda tutarsizliga yol acar).")
        return

    try:
        info = yf.Ticker(ticker).info
        fundamentals = {
            "trailing_pe": info.get("trailingPE"),
            "price_to_book": info.get("priceToBook"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "debt_to_equity": info.get("debtToEquity"),
            "return_on_equity": info.get("returnOnEquity"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "profit_margins": info.get("profitMargins"),
            "trailing_eps": info.get("trailingEps"),
            "book_value": info.get("bookValue"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
        }
        save_json(fundamentals_file, fundamentals)
    except Exception as e:
        print(f"[{code}] Temel veri alinamadi: {e}")

    veri["EMA_20"] = calculate_ema(veri["Close"], 20)
    veri["EMA_50"] = calculate_ema(veri["Close"], 50)
    veri["SuperTrend"] = calculate_supertrend(veri["High"], veri["Low"], veri["Close"])
    veri["MACD"] = calculate_macd(veri["Close"])
    veri["Stochastic_K"] = calculate_stochastic(veri["High"], veri["Low"], veri["Close"])
    veri["ATR"] = calculate_atr(veri["High"], veri["Low"], veri["Close"])
    veri["OBV"] = calculate_obv(veri["Close"], veri["Volume"])
    veri["ADX"] = calculate_adx(veri["High"], veri["Low"], veri["Close"])
    veri["RSI"] = calculate_rsi(veri["Close"], period=14)
    veri = veri.bfill().dropna()

    data = veri[FEATURES].copy()
    scalers = {}
    data_normalized = np.zeros((len(data), len(FEATURES)), dtype=float)
    for i, feature in enumerate(FEATURES):
        scaler = MinMaxScaler(feature_range=(0, 1))
        data_normalized[:, i] = scaler.fit_transform(data[[feature]]).flatten()
        scalers[feature] = scaler
    close_scaler = scalers["Close"]

    train_size = int(len(data_normalized) * 0.8)
    X_train, y_train = create_sequences(data_normalized[:train_size], SEQ_LENGTH)

    model = build_model(len(FEATURES))
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6)
    early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=0)

    if os.path.exists(model_weights_file):
        print(f"[{code}] Kayitli model agirliklari yukleniyor...")
        model.load_weights(model_weights_file)
        model.fit(X_train, y_train, epochs=20, batch_size=16, validation_split=0.15, verbose=0, callbacks=[reduce_lr, early_stop])
    else:
        print(f"[{code}] Model sifirdan egitiliyor...")
        model.fit(X_train, y_train, epochs=150, batch_size=16, validation_split=0.15, verbose=0, callbacks=[reduce_lr, early_stop])

    model.save_weights(model_weights_file)

    last_data = data_normalized[-SEQ_LENGTH:].copy()
    current_date = veri.index[-1]
    anchor_close = float(veri["Close"].iloc[-1])
    last_atr_val = float(veri["ATR"].iloc[-1])

    # Hisseye ozgu 30 gunluk oynaklik: her hissenin kendi 5 yillik gecmisinden
    # hesaplanir, sabit bir yuzde tum hisselere uygulanmaz. Sakin bir banka hissesi
    # ile oynak bir insaat hissesi (orn. ENKAI) farkli tahmin araligi almis olur.
    log_returns_30d = np.log(veri["Close"] / veri["Close"].shift(30)).dropna()
    if len(log_returns_30d) >= 30:
        historical_30d_vol = float(log_returns_30d.std())
    else:
        historical_30d_vol = 0.15  # yeterli gecmis yoksa guvenli varsayilan

    future_predictions, future_dates, future_lower, future_upper = [], [], [], []
    clipped_days = 0
    for i in range(30):
        current_date += timedelta(days=1)
        while current_date.dayofweek >= 5:
            current_date += timedelta(days=1)

        pred_norm = model.predict(last_data.reshape(1, SEQ_LENGTH, len(FEATURES)), verbose=0)[0][0]
        pred_real = close_scaler.inverse_transform([[pred_norm]])[0][0]

        # Her gunun tahmini bir onceki TAHMINE degil, gercek son kapanisa (anchor_close)
        # gore sinirlaniyor. Aksi halde kucuk bir yanlilik 30 gun boyunca katlanarak
        # gercekci olmayan (%50+ gibi) kacak tahminlere yol aciyordu.
        # Iki sinirdan (ATR bazli / hisseye ozgu oynaklik bazli) DAHA SIKI olani
        # kullaniliyor - bazi hisselerde model her gun tam sinira yapisip kacak
        # egilimini sinirin sekliyle gizleyebiliyordu; hisseye ozgu oynaklik tavani
        # (kendi 30 gunluk log-getiri std'sinin 1.5 kati) buna karsi ek guvence.
        atr_based_change = last_atr_val * 2.0 * ((i + 1) ** 0.5)
        vol_based_change = anchor_close * historical_30d_vol * 1.5 * (((i + 1) / 30) ** 0.5)
        max_total_change = min(atr_based_change, vol_based_change)
        bounded = np.clip(pred_real, anchor_close - max_total_change, anchor_close + max_total_change)
        if abs(bounded - pred_real) > 0.01:
            clipped_days += 1
        next_pred = round_to_market_tick(bounded)

        uncertainty = 1.0 + (i * 0.05)
        future_predictions.append(next_pred)
        future_lower.append(round_to_market_tick(next_pred - last_atr_val * uncertainty))
        future_upper.append(round_to_market_tick(next_pred + last_atr_val * uncertainty))
        future_dates.append(current_date)

        new_row = last_data[-1].copy()
        new_row[0] = close_scaler.transform([[next_pred]])[0][0]
        last_data = np.vstack([last_data[1:], new_row])

    save_json(indicators_file, {
        "date": veri.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(veri["Close"].iloc[-1]), 2),
        "rsi": round(float(veri["RSI"].iloc[-1]), 2),
        "macd": round(float(veri["MACD"].iloc[-1]), 2),
        "ema_20": round(float(veri["EMA_20"].iloc[-1]), 2),
        "ema_50": round(float(veri["EMA_50"].iloc[-1]), 2),
        "supertrend": round(float(veri["SuperTrend"].iloc[-1]), 2),
        "adx": round(float(veri["ADX"].iloc[-1]), 2),
        "atr": round(float(veri["ATR"].iloc[-1]), 2),
        "stochastic_k": round(float(veri["Stochastic_K"].iloc[-1]), 2),
    })

    # 30 gunun cogunda (>=20) model ham tahmini sinira carpiyorsa, bu seri gercek bir
    # sinyal degil, sadece cizdigimiz sinirin sekli demektir - LLM'e ve bota bunu
    # acikca isaretliyoruz ki sahte kesinlikte sayi verilmesin.
    forecast_low_confidence = clipped_days >= 20
    save_json(forecast_file, {
        "low_confidence": forecast_low_confidence,
        "clipped_days": clipped_days,
        "series": [
            {"date": d.strftime("%Y-%m-%d"), "predicted_price": p, "lower_bound": lb, "upper_bound": ub}
            for d, p, lb, ub in zip(future_dates, future_predictions, future_lower, future_upper)
        ],
    })

    today_price = float(veri["Close"].iloc[-1])
    pred_next_price = float(future_predictions[0])
    pred_return_pct = ((pred_next_price - today_price) / today_price) * 100.0

    trade_logs = load_json(trade_log_json, [])
    cash, shares, buy_price = state["cash"], state["shares"], state["buy_price"]
    action, reason, pnl_try, pnl_pct, shares_delta = None, None, 0.0, 0.0, 0

    if shares > 0:
        current_pnl_pct = ((today_price - buy_price) / buy_price) * 100.0
        if current_pnl_pct <= -STOP_LOSS_PCT:
            action, reason = "SELL", "STOP-LOSS"
        elif current_pnl_pct >= TAKE_PROFIT_PCT:
            action, reason = "SELL", "TAKE-PROFIT"
        elif pred_return_pct < 0:
            action, reason = "SELL", "MODEL_SIGNAL_SELL"
        else:
            reason = (f"Pozisyon korunuyor: mevcut PnL %{current_pnl_pct:.2f}, "
                      f"model yarin icin %{pred_return_pct:.2f} getiri bekliyor")

        if action == "SELL":
            sell_revenue = shares * today_price
            pnl_try = sell_revenue - (shares * buy_price)
            pnl_pct = current_pnl_pct
            shares_delta = shares
            cash += sell_revenue
            shares, buy_price = 0, 0.0
    else:
        if pred_return_pct >= BUY_SIGNAL_PCT:
            shares_to_buy = int(cash // today_price)
            if shares_to_buy > 0:
                cash -= shares_to_buy * today_price
                shares, buy_price, action = shares_to_buy, today_price, "BUY"
                shares_delta = shares_to_buy
            else:
                reason = f"Model alim sinyali verdi (%{pred_return_pct:.2f}) ama nakit yetersiz"
        else:
            reason = f"Alim sinyali yok: model yarin icin %{pred_return_pct:.2f} getiri bekliyor (esik: %{BUY_SIGNAL_PCT})"

    trade_logs.append({
        "date": today_str,
        "action": action if action else "NO_TRADE",
        "price": round(today_price, 2),
        "predicted_next_price": round(pred_next_price, 2),
        "predicted_return_pct": round(pred_return_pct, 2),
        "shares": shares_delta,
        "total_amount": round(shares_delta * today_price, 2),
        "pnl_try": round(pnl_try, 2),
        "pnl_pct": round(pnl_pct, 2),
        "reason": reason,
        "remaining_cash": round(cash, 2),
    })

    save_json(state_file, {"cash": cash, "shares": shares, "buy_price": buy_price, "last_date": today_str})
    save_json(trade_log_json, trade_logs)

    print(f"[{code}] {today_str} | Kapanis: {today_price:.2f} TRY | Yarin: {pred_next_price:.2f} TRY (%{pred_return_pct:+.2f}) | Karar: {action or 'NO_TRADE'}")


def main():
    if len(sys.argv) > 1:
        code = sys.argv[1].upper()
        if code not in BIST30:
            print(f"Uyari: {code} bilinen BIST30 listesinde degil, yine de deneniyor.")
        analyze_ticker(code)
        return

    for code in BIST30:
        try:
            analyze_ticker(code)
        except Exception as e:
            print(f"[{code}] HATA: {e}")


if __name__ == "__main__":
    main()
