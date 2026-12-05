import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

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

    close = df["Close"]
    e9 = close.ewm(span=9, adjust=False).mean()
    e36 = close.ewm(span=36, adjust=False).mean()
    vol = df["Volume"]
    vol_ok = vol.iloc[-1] > vol.rolling(14).mean().iloc[-1]
    st = supertrend_dir(df)[-1]

    up = e9.iloc[-2] <= e36.iloc[-2] and e9.iloc[-1] > e36.iloc[-1]
    dn = e9.iloc[-2] >= e36.iloc[-2] and e9.iloc[-1] < e36.iloc[-1]

    side = None
    if up and st == 1 and vol_ok:
        side = "BUY"
    elif dn and st == -1 and vol_ok:
        side = "SELL"

    print(f"cross_up={up} cross_down={dn} supertrend={st} volume_ok={vol_ok} -> {side}")

    if side:
        ora = last_end.astimezone(ZoneInfo("Europe/Rome")).strftime("%H:%M")
        notify(
            f"Oro M15: {side}",
            f"Segnale {side} alla chiusura delle {ora} (ora italiana). "
            f"Prezzo futures {close.iloc[-1]:.2f}. Apri a mano su MT5 se vuoi entrare.",
        )


if __name__ == "__main__":
    main()
