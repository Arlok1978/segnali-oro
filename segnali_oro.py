import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

SYMBOL = "GC=F"          # futures oro (ha il volume reale)
TOPIC = os.environ["NTFY_TOPIC"]


def notify(title, msg):
    requests.post(
        f"https://ntfy.sh/{TOPIC}",
        data=msg.encode("utf-8"),
        headers={"Title": title, "Priority": "high"},
        timeout=20,
    )


def supertrend_dir(df, period=9, mult=3.5):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    hl2 = (h + l) / 2
    bu = (hl2 + mult * atr).values
    bl = (hl2 - mult * atr).values
    cl = c.values
    fu, fl = bu.copy(), bl.copy()
    d = [1] * len(cl)
    for i in range(1, len(cl)):
        fu[i] = bu[i] if (bu[i] < fu[i - 1] or cl[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = bl[i] if (bl[i] > fl[i - 1] or cl[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == -1:
            d[i] = 1 if cl[i] > fu[i] else -1
        else:
            d[i] = -1 if cl[i] < fl[i] else 1
    return d


def h4_trend():
    """Trend a 4 ore: 1 se la chiusura 4h e' sopra la media a 200 periodi, -1 se sotto.
    L'indice e' il momento in cui la candela 4h e' chiusa, quindi nessun dato dal futuro."""
    h1 = yf.Ticker(SYMBOL).history(period="200d", interval="1h")
    h1 = h1.dropna(subset=["Close"])
    h1.index = h1.index.tz_convert("UTC")   # candele 4h allineate alle 00, 04, 08... UTC
    h4 = h1["Close"].resample("4h").last().dropna()
    sma = h4.rolling(200).mean()
    trend = np.sign(h4 - sma).dropna()
    trend.index = trend.index + pd.Timedelta(hours=4)
    return trend


def compute_side(df):
    close = df["Close"]
    e9 = close.ewm(span=9, adjust=False).mean()
    e36 = close.ewm(span=36, adjust=False).mean()
    vol = df["Volume"]
    vol_ok = bool(vol.iloc[-1] > vol.rolling(14).mean().iloc[-1])
    st = supertrend_dir(df)[-1]

    up = bool(e9.iloc[-2] <= e36.iloc[-2] and e9.iloc[-1] > e36.iloc[-1])
    dn = bool(e9.iloc[-2] >= e36.iloc[-2] and e9.iloc[-1] < e36.iloc[-1])

    side = None
    if up and st == 1 and vol_ok:
        side = "BUY"
    elif dn and st == -1 and vol_ok:
        side = "SELL"
    return side, up, dn, st, vol_ok


def main():
    if os.environ.get("TEST_MODE") == "true":
        notify("Test segnali oro", "Notifica di prova: tutto funziona.")
        print("Test inviato")
        return

    df = yf.Ticker(SYMBOL).history(period="10d", interval="15m")
    df = df.dropna(subset=["Close"])
    if len(df) < 60:
        print("Dati insufficienti")
        return

    now = datetime.now(timezone.utc)
    if df.index[-1].to_pydatetime() + timedelta(minutes=15) > now:
        df = df.iloc[:-1]  # scarta la candela ancora in formazione

    last_end = df.index[-1].to_pydatetime() + timedelta(minutes=15)
    if now - last_end > timedelta(minutes=16):
        print("Mercato chiuso o dati non recenti")
        return

    side, up, dn, st, vol_ok = compute_side(df)
    print(f"cross_up={up} cross_down={dn} supertrend={st} volume_ok={vol_ok} -> {side}")
    if not side:
        return

    # filtro di trend a 4 ore: solo operazioni nello stesso verso
    t4 = h4_trend()
    trend = t4.asof(pd.Timestamp(last_end)) if len(t4) else float("nan")
    print(f"trend 4h = {trend}")
    if (side == "BUY" and trend != 1) or (side == "SELL" and trend != -1):
        print(f"Filtro 4h: segnale {side} scartato (non in linea con il trend a 4 ore)")
        return

    ora = last_end.astimezone(ZoneInfo("Europe/Rome")).strftime("%H:%M")
    verso = "rialzista" if trend == 1 else "ribassista"
    notify(
        f"Oro M15: {side}",
        f"Segnale {side} alla chiusura delle {ora} (ora italiana), "
        f"in linea con il trend 4 ore {verso}. "
        f"Prezzo futures {df['Close'].iloc[-1]:.2f}. Apri a mano su MT5 se vuoi entrare.",
    )


if __name__ == "__main__":
    main()
