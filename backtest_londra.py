import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from segnali_oro import notify


def env(nome, default):
    return os.environ.get(nome) or default


FONTE = env("FONTE", "dukascopy")            # dukascopy (anni di storico) oppure yahoo (60 giorni)
ANNI = float(env("ANNI", "2"))               # anni di storico (solo dukascopy)
FUSO = env("FUSO", "Europe/Rome")            # fuso in cui sono scritti gli orari
CANDELA_RIF = env("CANDELA_RIF", "05:30")    # candela di apertura Londra (ora di apertura)
CANDELA_SEGNALE = env("CANDELA_SEGNALE", "06:00")  # prima candela che chiude dopo le 6:00
TARGET_PCT = 0.65
STOP_PCT = 0.90
CHIUSURA_FORZATA = "22:00"   # chiude a fine giornata; "" = resta dentro fino a target o stop
SPREAD_PCT = 0.03            # spread in % del prezzo (0.03 = 0,03%)
EMA_PERIODO = 9


def carica_dukascopy(anni):
    import dukascopy_python
    import dukascopy_python.instruments as ins

    nomi = [n for n in dir(ins) if n.startswith("INSTRUMENT") and "XAU" in n and "USD" in n]
    print("strumenti trovati:", nomi)
    candidati = [n for n in nomi if n.endswith("XAU_USD")] or nomi
    if not candidati:
        raise RuntimeError("strumento XAU/USD non trovato")
    strumento = getattr(ins, sorted(candidati, key=len)[0])
    fine = datetime.now()
    inizio = fine - timedelta(days=int(365 * anni))
    df = dukascopy_python.fetch(
        instrument=strumento,
        interval=dukascopy_python.INTERVAL_MIN_15,
        offer_side=dukascopy_python.OFFER_SIDE_BID,
        start=inizio,
        end=fine,
    )
    df = df.rename(columns=str.capitalize)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def carica_yahoo():
    import yfinance as yf

    df = yf.Ticker("GC=F").history(period="60d", interval="15m")
    return df.iloc[:-1]  # scarta l'ultima candela, forse non chiusa


def carica_dati():
    nota = ""
    if FONTE == "dukascopy":
        try:
            df = carica_dukascopy(ANNI)
            return prepara(df), f"Dukascopy XAUUSD spot, {ANNI:g} anni"
        except Exception as e:
            print("Dukascopy non disponibile:", repr(e))
            nota = f"Dukascopy non disponibile ({repr(e)[:200]}), uso Yahoo. "
    df = carica_yahoo()
    return prepara(df), nota + "Yahoo GC=F futures, 60 giorni"


def prepara(df):
    df = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    df.index = df.index.tz_convert("UTC")
    df = df[~df.index.duplicated()].sort_index()
    return df


def minuti(hhmm):
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def genera_segnali(df, conferma):
    """Lista di (posizione candela segnale, lato). Lato: 1 = buy, -1 = sell."""
    local = df.index.tz_convert(FUSO)
    hm = local.strftime("%H:%M").values
    o = df["Open"].values
    c = df["Close"].values
    ema = df["Close"].ewm(span=EMA_PERIODO, adjust=False).mean().values
    delta = minuti(CANDELA_SEGNALE) - minuti(CANDELA_RIF)
    out = []
    for i in np.where(hm == CANDELA_SEGNALE)[0]:
        if i + 1 >= len(df):
            continue
        if df.index[i + 1] - df.index[i] != pd.Timedelta(minutes=15):
            continue  # buco nei dati o mercato chiuso
        if c[i] > ema[i]:
            lato = 1
        elif c[i] < ema[i]:
            lato = -1
        else:
            continue
        if conferma:
            if delta <= 0 or delta % 15:
                continue
            j = i - delta // 15
            if j < 0 or df.index[j] != df.index[i] - pd.Timedelta(minutes=delta):
                continue
            dir_rif = 1 if c[j] > o[j] else (-1 if c[j] < o[j] else 0)
            if dir_rif != lato:
                continue
        out.append((int(i), lato))
    return out


def simula(df, segnali):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    local = df.index.tz_convert(FUSO)
    hm = local.strftime("%H:%M").values
    giorno = np.array([d.toordinal() for d in local.date])
    trades = []
    for i, lato in segnali:
        start = i + 1                         # entra all'apertura della candela successiva
        entry = o[start]
        tp = entry * (1 + lato * TARGET_PCT / 100)
        sl = entry * (1 - lato * STOP_PCT / 100)
        esito = None
        exit_price = None
        j = start
        while j < n:
            if CHIUSURA_FORZATA and j > start and (
                giorno[j] > giorno[start] or hm[j] >= CHIUSURA_FORZATA
            ):
                exit_price, esito = o[j], "orario"
                break
            if lato == 1:
                if o[j] <= sl:
                    exit_price, esito = o[j], "stop"
                elif o[j] >= tp:
                    exit_price, esito = o[j], "target"
                elif l[j] <= sl:            # se tocca entrambi nella stessa candela vale lo stop
                    exit_price, esito = sl, "stop"
                elif h[j] >= tp:
                    exit_price, esito = tp, "target"
            else:
                if o[j] >= sl:
                    exit_price, esito = o[j], "stop"
                elif o[j] <= tp:
                    exit_price, esito = o[j], "target"
                elif h[j] >= sl:
                    exit_price, esito = sl, "stop"
                elif l[j] <= tp:
                    exit_price, esito = tp, "target"
            if esito:
                break
            j += 1
        if esito is None:
            exit_price, esito = c[n - 1], "fine dati"
        pnl = lato * (exit_price - entry) - entry * SPREAD_PCT / 100
        trades.append({
            "lato": lato,
            "pnl": float(pnl),
            "pct": float(pnl / entry * 100),
            "esito": esito,
        })
    return trades


def riepilogo(nome, trades):
    if not trades:
        return f"{nome}: nessuna operazione"
    p = np.array([t["pnl"] for t in trades])
    pct = np.array([t["pct"] for t in trades])
    wins = p[p > 0]
    losses = p[p <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    eq = np.concatenate([[0.0], np.cumsum(p)])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    buys = sum(1 for t in trades if t["lato"] == 1)
    esiti = {k: sum(1 for t in trades if t["esito"] == k) for k in ("target", "stop", "orario")}
    meta = len(p) // 2
    return (
        f"{nome}: {len(p)} op ({buys} buy, {len(p) - buys} sell) | "
        f"vinte {len(wins)} ({100 * len(wins) / len(p):.0f}%) | "
        f"target {esiti['target']}, stop {esiti['stop']}, a fine giornata {esiti['orario']} | "
        f"netto {p.sum():+.0f}$ ({pct.sum():+.1f}%) | medio {p.mean():+.2f}$ | "
        f"PF {pf:.2f} | calo max {dd:.0f}$ | "
        f"prima metà {p[:meta].sum():+.0f}$, seconda metà {p[meta:].sum():+.0f}$"
    )


def main():
    df, descr = carica_dati()
    if len(df) < 500:
        notify("Backtest Londra", "Dati insufficienti per il backtest.")
        print("Dati insufficienti")
        return
    giorni = (df.index[-1] - df.index[0]).days
    pareggio = STOP_PCT / (STOP_PCT + TARGET_PCT) * 100
    lines = [
        f"Backtest apertura Londra, M15. Dati: {descr}, {len(df)} candele, circa {giorni} giorni.",
        f"Orari nel fuso {FUSO}: riferimento {CANDELA_RIF}, segnale candela {CANDELA_SEGNALE} "
        f"(chiude 15 min dopo), EMA {EMA_PERIODO}. Target {TARGET_PCT}%, stop {STOP_PCT}%, "
        f"chiusura {CHIUSURA_FORZATA or 'nessuna'}, spread {SPREAD_PCT}%.",
        f"Per andare in pari servono almeno il {pareggio:.0f}% di vincite (prima dei costi). "
        f"USD per 0,01 lotti.",
        riepilogo("Base (solo EMA 9)", simula(df, genera_segnali(df, False))),
        riepilogo(f"Con conferma candela {CANDELA_RIF}", simula(df, genera_segnali(df, True))),
    ]
    msg = "\n".join(lines)
    print(msg)
    notify("Backtest apertura Londra", msg)


if __name__ == "__main__":
    main()
