"""Strategia ORO-SESSIONE V2 (con FORZATA opzionale).

MODO=backtest     : simula la strategia su candele da 1 ora e manda il riepilogo su ntfy.
MODO=scansione    : ripete il backtest variando soglie e TP/SL attorno ai valori scelti (robustezza).
MODO=segnale      : alla chiusura della sessione calcola il segnale per la sessione dopo.
MODO=segnale_test : come segnale, ma in qualsiasi momento (usa l'ultima sessione chiusa).

Parametri: variabili d'ambiente oppure testo "chiave=valore" nel campo OPZIONI,
per esempio  soglie=percento forzata=1 spread_pct=0.03 tp_r1=25
"""
import itertools
import os
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from segnali_oro import notify

# le OPZIONI (testo libero chiave=valore) hanno la precedenza sulle variabili d'ambiente
OPZ = {}
for _p in re.split(r"[\s,;]+", os.environ.get("OPZIONI", "").strip()):
    if "=" in _p:
        _k, _v = _p.split("=", 1)
        OPZ[_k.strip().lower()] = _v.strip()


def env(nome, default):
    return OPZ.get(nome.lower()) or os.environ.get(nome) or default


# ----------------------------- PARAMETRI -----------------------------
MODO = env("MODO", "backtest")              # backtest, scansione, segnale, segnale_test
FONTE = env("FONTE", "yahoo")               # yahoo (circa 2 anni, futures) o dukascopy (anni, spot)
ANNI = float(env("ANNI", "2"))              # anni di storico (solo dukascopy)
FUSO = env("FUSO", "Europe/Rome")           # fuso degli orari
FINE_SESSIONE = env("FINE_SESSIONE", "22:00")   # chiusura sessione (ora nel fuso sopra)
MIN_BARRE = int(env("MIN_BARRE", "12"))     # sessioni con meno candele 1h vengono scartate

SOGLIE = env("SOGLIE", "punti")             # punti (come nel documento) oppure percento
RIF_PREZZO = float(env("RIF_PREZZO", "3650"))   # prezzo di riferimento dei valori in punti
# in modalita' percento ogni soglia e ogni TP/SL viene moltiplicato per (prezzo / RIF_PREZZO)

USA_FORZATA = env("FORZATA", "0") == "1"    # 0 = V2 pura (nessuna operazione se nessuna regola), 1 = con FORZATA

DIFF_PICCOLO = float(env("DIFF_PICCOLO", "30"))   # |Diff| fino a 30 punti = piccolo
DIFF_GRANDE = float(env("DIFF_GRANDE", "80"))     # |Diff| oltre 80 punti = grande
DIST_LONTANO = float(env("DIST_LONTANO", "40"))   # |Close - MA5| oltre 40 punti = lontano
MA_SESSIONI = int(env("MA_SESSIONI", "5"))        # media delle ultime 5 chiusure di sessione

TP_R1, SL_R1 = float(env("TP_R1", "20")), float(env("SL_R1", "40"))        # regola 1
TP_R2, SL_R2 = float(env("TP_R2", "20")), float(env("SL_R2", "100"))       # regola 2
TP_FORZ, SL_FORZ = float(env("TP_FORZ", "20")), float(env("SL_FORZ", "40"))  # FORZATA

SPREAD_PCT = float(env("SPREAD_PCT", "0.03"))   # spread in % del prezzo, pagato una volta a operazione
AMBIGUA = env("AMBIGUA", "stop")                # candela che tocca TP e SL: "stop" (prudente) o "target"


def parametri():
    return {"piccolo": DIFF_PICCOLO, "grande": DIFF_GRANDE, "lontano": DIST_LONTANO,
            "tp1": TP_R1, "sl1": SL_R1, "tp2": TP_R2, "sl2": SL_R2,
            "tpf": TP_FORZ, "slf": SL_FORZ}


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


def scala(prezzo):
    return prezzo / RIF_PREZZO if SOGLIE == "percento" else 1.0


def taglia(diff, prezzo, P):
    a, k = abs(diff), scala(prezzo)
    return "piccolo" if a <= P["piccolo"] * k else ("medio" if a <= P["grande"] * k else "grande")


def decidi(diff, dist, prezzo, P):
    """Ritorna (lato, regola, tp, sl) in punti oppure None. Lato: 1 = LONG, -1 = SHORT."""
    if np.isnan(diff) or np.isnan(dist):
        return None
    k = scala(prezzo)
    if 0 < diff <= P["piccolo"] * k:                                   # regola 1: piccolo UP -> LONG
        return 1, "R1", P["tp1"] * k, P["sl1"] * k
    if abs(diff) > P["grande"] * k and abs(dist) > P["lontano"] * k:   # regola 2: verso la media
        return (-1 if dist > 0 else 1), "R2", P["tp2"] * k, P["sl2"] * k
    if USA_FORZATA:                                                    # FORZATA (opzionale)
        if diff > 0:
            return 1, "FORZ", P["tpf"] * k, P["slf"] * k
        if diff < 0:
            return -1, "FORZ", P["tpf"] * k, P["slf"] * k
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
def esegui(sess, barre, P, opposti=False):
    chiavi = list(sess.index)
    out = []
    for i in range(1, len(chiavi) - 1):
        r = sess.iloc[i]
        dec = decidi(r["diff"], r["dist"], r["close"], P)
        if dec is None:
            continue
        if (chiavi[i + 1] - chiavi[i]).days > 4:
            continue  # buco nei dati
        lato, regola, tp, sl = dec
        t = simula_trade(barre[chiavi[i + 1]], -lato if opposti else lato, tp, sl)
        t["regola"] = regola
        out.append(t)
    return out


def stat(trades):
    p = np.array([t["pnl"] for t in trades])
    wins, losses = p[p > 0], p[p <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return p, pf


def riga(nome, trades):
    if not trades:
        return f"{nome}: nessuna operazione"
    p, pf = stat(trades)
    n = len(p)
    ntp = sum(t["esito"] == "target" for t in trades)
    nsl = sum(t["esito"] == "stop" for t in trades)
    nor = sum(t["esito"] == "orario" for t in trades)
    pari = 100 * np.mean([t["sl"] / (t["sl"] + t["tp"]) for t in trades])
    eq = np.concatenate([[0.0], np.cumsum(p)])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    quarti = " ".join(f"{q.sum():+.0f}" for q in np.array_split(p, 4)) if n >= 8 else "-"
    return (
        f"{nome}: {n} op | TP-first {100 * ntp / n:.0f}% (pareggio ~{pari:.0f}%) | "
        f"stop {nsl}, fine sessione {nor} | netto {p.sum():+.0f}$ | medio {p.mean():+.2f}$ | "
        f"PF {pf:.2f} | calo max {dd:.0f}$ | quarti: {quarti}"
    )


def intestazione(descr, sess):
    chiavi = list(sess.index)
    soglie = (f"percento (valori scalati su {RIF_PREZZO:g})" if SOGLIE == "percento" else "punti")
    return [
        f"ORO-SESSIONE. Dati: {descr}. {len(sess)} sessioni dal {chiavi[0]} al {chiavi[-1]}, "
        f"fuso {FUSO}, chiusura sessione {FINE_SESSIONE}.",
        f"Soglie in {soglie}: piccolo {DIFF_PICCOLO:g}, grande {DIFF_GRANDE:g}, lontano {DIST_LONTANO:g}. "
        f"TP/SL: R1 {TP_R1:g}/{SL_R1:g}, R2 {TP_R2:g}/{SL_R2:g}"
        + (f", FORZATA {TP_FORZ:g}/{SL_FORZ:g}" if USA_FORZATA else ", FORZATA spenta (V2 pura)")
        + f". Spread {SPREAD_PCT}%, ambigue = {AMBIGUA}. USD per 0,01 lotti.",
    ]


def backtest():
    df, descr = carica_dati()
    sess, barre = costruisci_sessioni(df)
    P = parametri()
    reali = esegui(sess, barre, P)
    righe = intestazione(descr, sess)
    righe.append(riga("STRATEGIA", reali))
    righe.append(riga("Regola 1", [t for t in reali if t["regola"] == "R1"]))
    righe.append(riga("Regola 2", [t for t in reali if t["regola"] == "R2"]))
    if USA_FORZATA:
        righe.append(riga("FORZATA", [t for t in reali if t["regola"] == "FORZ"]))
    righe.append(riga("Controllo: direzione opposta", esegui(sess, barre, P, opposti=True)))
    msg = "\n".join(righe)
    print(msg)
    notify("Backtest oro sessioni", msg)


def riassunto(nome, risultati):
    """risultati = lista di (etichetta, netto, pf, n)."""
    nets = np.array([r[1] for r in risultati])
    pfs = np.array([r[2] for r in risultati])
    best = max(risultati, key=lambda r: r[1])
    worst = min(risultati, key=lambda r: r[1])
    return (
        f"{nome}: {len(risultati)} combinazioni | positive {int((nets > 0).sum())}/{len(nets)} | "
        f"netto mediano {np.median(nets):+.0f}$ (min {nets.min():+.0f}$, max {nets.max():+.0f}$) | "
        f"PF mediano {np.median(pfs):.2f}\n"
        f"   peggiore: {worst[0]} ({worst[1]:+.0f}$, {worst[3]} op); migliore: {best[0]} ({best[1]:+.0f}$, {best[3]} op)"
    )


def scansione():
    df, descr = carica_dati()
    sess, barre = costruisci_sessioni(df)
    base = parametri()
    f3 = (0.8, 1.0, 1.2)

    soglie = []
    for fp, fg, fl in itertools.product(f3, f3, f3):
        P = dict(base, piccolo=base["piccolo"] * fp, grande=base["grande"] * fg, lontano=base["lontano"] * fl)
        tr = esegui(sess, barre, P)
        if tr:
            p, pf = stat(tr)
            soglie.append((f"piccolo {P['piccolo']:.0f}, grande {P['grande']:.0f}, lontano {P['lontano']:.0f}",
                           float(p.sum()), float(pf), len(tr)))

    tpsl = []
    for ft, fs in itertools.product((0.75, 1.0, 1.25), (0.75, 1.0, 1.25)):
        P = dict(base,
                 tp1=base["tp1"] * ft, tp2=base["tp2"] * ft, tpf=base["tpf"] * ft,
                 sl1=base["sl1"] * fs, sl2=base["sl2"] * fs, slf=base["slf"] * fs)
        tr = esegui(sess, barre, P)
        if tr:
            p, pf = stat(tr)
            tpsl.append((f"TP x{ft:g}, SL x{fs:g}", float(p.sum()), float(pf), len(tr)))

    righe = intestazione(descr, sess)
    righe.append("Scansione di robustezza: un buon risultato deve restare positivo anche cambiando un poco i numeri.")
    righe.append(riassunto("Soglie +-20%", soglie))
    righe.append(riassunto("TP/SL (TP -25%..+25%, SL -25%..+25%)", tpsl))
    righe.append(riga("Valori scelti", esegui(sess, barre, base)))
    msg = "\n".join(righe)
    print(msg)
    notify("Scansione oro sessioni", msg)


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
    P = parametri()
    r = sess.iloc[-1]
    base = (f"{'PROVA - ' if test else ''}Sessione chiusa {sess.index[-1]}: close {r['close']:.2f}, "
            f"diff {r['diff']:+.1f} ({taglia(r['diff'], r['close'], P)}), MA5 {r['ma5']:.1f}, "
            f"distanza {r['dist']:+.1f}.")
    dec = decidi(r["diff"], r["dist"], r["close"], P)
    if dec is None:
        notify("Oro sessione: nessun segnale", base + " Nessuna regola attiva: domani non operare.")
        return
    lato, regola, tp, sl = dec
    nome = {"R1": "Regola 1", "R2": "Regola 2", "FORZ": "FORZATA (confidenza bassa)"}[regola]
    liv = round(r["close"] / 100) * 100
    verso = "LONG" if lato == 1 else "SHORT"
    msg = (
        f"{base}\n"
        f"Segnale per la prossima sessione: {verso} - {nome}.\n"
        f"Entry all'apertura della sessione, solo se il prezzo e' entro 5 punti dall'open. "
        f"TP entry {'+' if lato == 1 else '-'}{tp:.0f}, SL entry {'-' if lato == 1 else '+'}{sl:.0f}.\n"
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
    elif MODO == "scansione":
        scansione()
    else:
        backtest()
