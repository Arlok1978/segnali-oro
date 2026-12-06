"""Strategia ORO-SESSIONE V2 + FORZATA.

MODO=backtest : simula la strategia su candele da 1 ora e manda il riepilogo su ntfy.
MODO=segnale  : alla chiusura della sessione calcola il segnale per la sessione dopo.
MODO=segnale_test : come segnale, ma in qualsiasi momento (usa l'ultima sessione chiusa).
"""
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from segnali_oro import notify


def env(nome, default):
    return os.environ.get(nome) or default


# ----------------------------- PARAMETRI -----------------------------
MODO = env("MODO", "backtest")                  # backtest, segnale oppure segnale_test
FONTE = env("FONTE", "yahoo")                   # yahoo (circa 2 anni, futures) o dukascopy (anni, spot)
ANNI = float(env("ANNI", "2"))                  # anni di storico (solo dukascopy)
FUSO = env("FUSO", "Europe/Rome")               # fuso degli orari
FINE_SESSIONE = env("FINE_SESSIONE", "22:00")   # chiusura sessione (ora nel fuso sopra)
MIN_BARRE = 12                                  # sessioni con meno candele 1h vengono scartate

DIFF_PICCOLO = float(env("DIFF_PICCOLO", "30"))   # |Diff| fino a 30 punti = piccolo
DIFF_GRANDE = float(env("DIFF_GRANDE", "80"))     # |Diff| oltre 80 punti = grande
DIST_LONTANO = float(env("DIST_LONTANO", "40"))   # |Close - MA5| oltre 40 punti = lontano
MA_SESSIONI = 5                                   # media delle ultime 5 chiusure di sessione

TP_R1, SL_R1 = 20.0, 40.0       # regola 1 (piccolo UP -> LONG)
TP_R2, SL_R2 = 20.0, 100.0      # regola 2 (grande e lontano -> verso la media)
TP_FORZ, SL_FORZ = 20.0, 40.0   # FORZATA (direzione del Diff)

SPREAD_PCT = float(env("SPREAD_PCT", "0.03"))   # spread in % del prezzo, pagato una volta a operazione
AMBIGUA = env("AMBIGUA", "stop")                # candela che tocca TP e SL: "stop" (prudente) o "target"


# ------------------------------- DATI --------------------------------
def carica_yahoo(periodo):
    import yfinance as yf

    return yf.Ticker("GC=F").history(period=periodo, interval="1h")


def carica_dukascopy(anni):
    import dukascopy_python

    fine = datetime.now()
    inizio = fine - timedelta(days=int(365 * anni))
    df = dukascopy_python.fetch(
        instrument="XAU/USD",
        interval=dukascopy_python.INTERVAL_HOUR_1,
        offer_side=dukascopy_python.OFFER_SIDE_BID,
        start=inizio,
        end=fine,
    )
    df = df.rename(columns=str.capitalize)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def prepara(df):
    df = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    df.index = df.index.tz_convert("UTC")
    return df[~df.index.duplicated()].sort_index()


def carica_dati():
    nota = ""
    if FONTE == "dukascopy":
        try:
            return prepara(carica_dukascopy(ANNI)), f"Dukascopy XAUUSD spot, {ANNI:g} anni"
        except Exception as e:
            print("Dukascopy non disponibile:", repr(e))
            nota = f"Dukascopy non disponibile ({repr(e)[:150]}), uso Yahoo. "
    return prepara(carica_yahoo("730d")), nota + "Yahoo GC=F futures, circa 2 anni"


# ----------------------------- SESSIONI -------------------------------
def costruisci_sessioni(df):
    """Raggruppa le candele 1h in sessioni che finiscono a FINE_SESSIONE."""
    h, m = FINE_SESSIONE.split(":")
    sposta = timedelta(hours=24) - timedelta(hours=int(h), minutes=int(m))
    local = df.index.tz_convert(FUSO)
    df = df.copy()
    df["sid"] = (local + sposta).date
    g = df.groupby("sid")
    sess = g.agg(open=("Open", "first"), high=("High", "max"), low=("Low", "min"),
                 close=("Close", "last"), n=("Close", "count"))
    sess = sess[sess["n"] >= MIN_BARRE].copy()
    sess["diff"] = sess["close"].diff()
    sess["ma5"] = sess["close"].rolling(MA_SESSIONI).mean()
    sess["dist"] = sess["close"] - sess["ma5"]
    barre = {k: v[["Open", "High", "Low", "Close"]].values for k, v in g}
    return sess, barre


def taglia(diff):
    a = abs(diff)
    return "piccolo" if a <= DIFF_PICCOLO else ("medio" if a <= DIFF_GRANDE else "grande")


def decidi(diff, dist):
    """Ritorna (lato, regola, tp, sl) oppure None. Lato: 1 = LONG, -1 = SHORT."""
    if np.isnan(diff) or np.isnan(dist):
        return None
    if 0 < diff <= DIFF_PICCOLO:                          # regola 1: piccolo UP -> LONG
        return 1, "R1", TP_R1, SL_R1
    if abs(diff) > DIFF_GRANDE and abs(dist) > DIST_LONTANO:   # regola 2: verso la media
        return (-1 if dist > 0 else 1), "R2", TP_R2, SL_R2
    if diff > 0:                                          # FORZATA
        return 1, "FORZ", TP_FORZ, SL_FORZ
    if diff < 0:
        return -1, "FORZ", TP_FORZ, SL_FORZ
    return None


def simula_trade(b, lato, tp_pt, sl_pt):
    """b = candele 1h della sessione successiva (Open, High, Low, Close). TP-first in ordine."""
    o, h, l, c = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    entry = o[0]
    tp = entry + lato * tp_pt
    sl = entry - lato * sl_pt
    esito, uscita, amb = "orario", c[-1], False
    for k in range(len(o)):
        if k > 0:   # gap all'apertura di una candela successiva
            if (lato == 1 and o[k] <= sl) or (lato == -1 and o[k] >= sl):
                esito, uscita = "stop", o[k]
                break
            if (lato == 1 and o[k] >= tp) or (lato == -1 and o[k] <= tp):
                esito, uscita = "target", o[k]
                break
        tocca_tp = h[k] >= tp if lato == 1 else l[k] <= tp
        tocca_sl = l[k] <= sl if lato == 1 else h[k] >= sl
        if tocca_tp and tocca_sl:
            amb = True
            esito = "stop" if AMBIGUA == "stop" else "target"
            uscita = sl if esito == "stop" else tp
            break
        if tocca_tp:
            esito, uscita = "target", tp
            break
        if tocca_sl:
            esito, uscita = "stop", sl
            break
    pnl = lato * (uscita - entry) - entry * SPREAD_PCT / 100
    return {"esito": esito, "pnl": float(pnl), "amb": amb, "tp": tp_pt, "sl": sl_pt}


# ------------------------------ BACKTEST ------------------------------
def riga(nome, trades):
    if not trades:
        return f"{nome}: nessuna operazione"
    p = np.array([t["pnl"] for t in trades])
    n = len(p)
    ntp = sum(t["esito"] == "target" for t in trades)
    nsl = sum(t["esito"] == "stop" for t in trades)
    nor = sum(t["esito"] == "orario" for t in trades)
    namb = sum(t["amb"] for t in trades)
    pari = 100 * np.mean([t["sl"] / (t["sl"] + t["tp"]) for t in trades])
    wins, losses = p[p > 0], p[p <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    eq = np.concatenate([[0.0], np.cumsum(p)])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    meta = n // 2
    return (
        f"{nome}: {n} op | TP-first {100 * ntp / n:.0f}% (pareggio circa {pari:.0f}%) | "
        f"stop {nsl}, fine sessione {nor}, ambigue {namb} | netto {p.sum():+.0f}$ | "
        f"medio {p.mean():+.2f}$ | PF {pf:.2f} | calo max {dd:.0f}$ | "
        f"prima metà {p[:meta].sum():+.0f}$, seconda {p[meta:].sum():+.0f}$"
    )


def backtest():
    df, descr = carica_dati()
    sess, barre = costruisci_sessioni(df)
    chiavi = list(sess.index)
    reali, opposti = [], []
    for i in range(1, len(chiavi) - 1):
        dec = decidi(sess.iloc[i]["diff"], sess.iloc[i]["dist"])
        if dec is None:
            continue
        if (chiavi[i + 1] - chiavi[i]).days > 4:
            continue  # buco nei dati
        lato, regola, tp, sl = dec
        b = barre[chiavi[i + 1]]
        t = simula_trade(b, lato, tp, sl)
        t["regola"] = regola
        reali.append(t)
        o = simula_trade(b, -lato, tp, sl)
        o["regola"] = regola
        opposti.append(o)

    v2 = [t for t in reali if t["regola"] in ("R1", "R2")]
    msg = "\n".join([
        f"Backtest ORO-SESSIONE V2 + FORZATA. Dati: {descr}. {len(sess)} sessioni "
        f"dal {chiavi[0]} al {chiavi[-1]}, fuso {FUSO}, chiusura sessione {FINE_SESSIONE}.",
        f"Soglie: piccolo {DIFF_PICCOLO:g}, grande {DIFF_GRANDE:g}, lontano {DIST_LONTANO:g}. "
        f"TP/SL: R1 {TP_R1:g}/{SL_R1:g}, R2 {TP_R2:g}/{SL_R2:g}, FORZATA {TP_FORZ:g}/{SL_FORZ:g}. "
        f"Spread {SPREAD_PCT}%, ambigue = {AMBIGUA}. USD per 0,01 lotti.",
        riga("V2 pura (R1+R2)", v2),
        riga("Regola 1", [t for t in reali if t["regola"] == "R1"]),
        riga("Regola 2", [t for t in reali if t["regola"] == "R2"]),
        riga("FORZATA", [t for t in reali if t["regola"] == "FORZ"]),
        riga("COMPLETA", reali),
        riga("Controllo: direzione opposta", opposti),
    ])
    print(msg)
    notify("Backtest oro sessioni", msg)


# ------------------------------- SEGNALE ------------------------------
def segnale(test=False):
    h, m = (int(x) for x in FINE_SESSIONE.split(":"))
    ora = datetime.now(ZoneInfo(FUSO))
    fine = ora.replace(hour=h, minute=m, second=0, microsecond=0)
    if not test and (ora.weekday() > 4 or not (fine <= ora < fine + timedelta(minutes=55))):
        print("Fuori dall'orario di chiusura sessione: nessun segnale", ora)
        return
    df = prepara(carica_yahoo("30d"))
    sess, _ = costruisci_sessioni(df)
    if len(sess) < MA_SESSIONI + 1 or (not test and sess.index[-1] != ora.date()):
        print("Sessione di oggi non ancora disponibile nei dati")
        return
    r = sess.iloc[-1]
    dec = decidi(r["diff"], r["dist"])
    base = (f"{'PROVA - ' if test else ''}Sessione chiusa {sess.index[-1]}: close {r['close']:.2f}, diff {r['diff']:+.1f} "
            f"({taglia(r['diff'])}), MA5 {r['ma5']:.1f}, distanza {r['dist']:+.1f}.")
    if dec is None:
        notify("Oro sessione: nessun segnale", base + " Nessuna direzione.")
        return
    lato, regola, tp, sl = dec
    nome = {"R1": "Regola 1 (V2)", "R2": "Regola 2 (V2)", "FORZ": "FORZATA (confidenza bassa)"}[regola]
    liv = round(r["close"] / 100) * 100
    verso = "LONG" if lato == 1 else "SHORT"
    msg = (
        f"{base}\n"
        f"Segnale per la prossima sessione: {verso} - {nome}.\n"
        f"Entry all'apertura della sessione, solo se il prezzo e' entro 5 punti dall'open. "
        f"TP entry {'+' if lato == 1 else '-'}{tp:g}, SL entry {'-' if lato == 1 else '+'}{sl:g}.\n"
        f"Livello 100 piu' vicino: {liv} ({abs(r['close'] - liv):.0f} punti). "
        f"Dati Yahoo (futures): controlla i numeri sul grafico Plus500."
    )
    print(msg)
    notify(f"Oro domani: {verso} {regola}", msg)


if __name__ == "__main__":
    if MODO == "segnale":
        segnale()
    elif MODO == "segnale_test":
        segnale(test=True)      # prova in qualsiasi momento: usa l'ultima sessione chiusa
    else:
        backtest()
