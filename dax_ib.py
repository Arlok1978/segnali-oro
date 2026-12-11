"""Strategia DAX 40 - Initial Balance (IB) con regime trend / range / neutra.

MODO=backtest  : simula la strategia su candele M5 e manda il riepilogo su ntfy.
MODO=scansione : ripete il backtest variando i parametri principali (robustezza).
MODO=mappa     : alle 10:00 calcola IB, regime e livelli della giornata e li manda su ntfy.

Parametri: variabili d'ambiente oppure testo "chiave=valore" nel campo OPZIONI,
per esempio  acc_candele=3 tp2_mult=1.5 spread_punti=1.2
"""
import itertools
import os
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from segnali_oro import notify

OPZ = {}
for _p in re.split(r"[\s,;]+", os.environ.get("OPZIONI", "").strip()):
    if "=" in _p:
        _k, _v = _p.split("=", 1)
        OPZ[_k.strip().lower()] = _v.strip()


def env(nome, default):
    return OPZ.get(nome.lower()) or os.environ.get(nome) or default


def mm(hhmm):
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


# ----------------------------- PARAMETRI -----------------------------
MODO = env("MODO", "backtest")                # backtest, scansione, mappa
FONTE = env("FONTE", "dukascopy")             # dukascopy (anni, DAX CFD) oppure yahoo (60 giorni, ^GDAXI)
ANNI = float(env("ANNI", "3"))                # anni di storico (solo dukascopy)
FUSO = env("FUSO", "Europe/Rome")             # fuso degli orari
IB_INI, IB_FIN = mm(env("IB_INIZIO", "09:00")), mm(env("IB_FINE", "10:00"))   # Initial Balance

# --- regime (deciso alle 10:00) ---
STORIA_GIORNI = int(env("STORIA_GIORNI", "20"))   # giorni di confronto per la larghezza IB
STORIA_MIN = int(env("STORIA_MIN", "10"))         # giorni minimi di storia per decidere
STRETTO = float(env("STRETTO", "0.35"))           # IB stretto = rango larghezza <= 0,35 (TREND)
LARGO = float(env("LARGO", "0.65"))               # IB largo = rango larghezza >= 0,65 (RANGE)
LATO_MIN = float(env("LATO_MIN", "0.80"))         # TREND: quota di chiusure IB dallo stesso lato del VWAP
ATT_MIN = int(env("ATT_MIN", "2"))                # RANGE: attraversamenti del VWAP durante l'IB
PEND_TREND = float(env("PEND_TREND", "0.15"))     # TREND: pendenza VWAP nell'IB (in larghezze IB)
PEND_PIATTA = float(env("PEND_PIATTA", "0.15"))   # RANGE: VWAP piatto se |pendenza| <= questo

# --- orari ---
ULTIMO_INGRESSO = mm(env("ULTIMO_INGRESSO", "11:15"))   # nessun nuovo ingresso dopo
TIME_STOP = mm(env("TIME_STOP", "11:30"))               # se TP1 non preso, chiude
CHIUSURA_FINALE = mm(env("CHIUSURA_FINALE", "17:25"))   # chiude quanto resta (dopo TP1)

# --- setup TREND (breakout con accettazione) ---
ACC_CANDELE = int(env("ACC_CANDELE", "2"))        # candele M5 che restano oltre il livello (2 = 10 minuti)
ENTRATA = env("ENTRATA", "primo")                 # conferma, retest oppure primo (il primo che scatta)
TOLL_RETEST = float(env("TOLL_RETEST", "0"))      # tolleranza in punti sul tocco del livello
STOP_MODO = env("STOP_MODO", "auto")              # ib_low (oltre l'altro estremo), ib_mid oppure auto
RISCHIO_MAX = float(env("RISCHIO_MAX", "150"))    # auto: se il rischio supera i punti, stop a IB mid
TP1_MULT = float(env("TP1_MULT", "1.0"))          # TP1 = entry + 1 x larghezza IB
TP2_MULT = float(env("TP2_MULT", "2.0"))          # TP2 = entry + 2 x larghezza IB (il documento dice 1,5-2)
QUOTA_TP1 = float(env("QUOTA_TP1", "0.5"))        # quota venduta a TP1
SPOSTA_BE = env("SPOSTA_BE", "1") == "1"          # dopo TP1 stop a pareggio
TRAIL_MULT = float(env("TRAIL_MULT", "0.5"))      # trailing sul resto: massimo - 0,5 x larghezza IB
INVAL = env("INVAL", "1") == "1"                  # esce se una candela chiude di nuovo dentro l'IB

# --- setup RANGE (fade degli estremi) ---
WICK_MIN = float(env("WICK_MIN", "0.5"))          # coda del rifiuto >= 50% del range della candela
REINGRESSO = int(env("REINGRESSO", "3"))          # rientro in IB entro 3 candele dalla rottura
STOP_BUFFER = float(env("STOP_BUFFER", "3"))      # punti oltre il minimo/massimo fallito
RISCHIO_MIN = float(env("RISCHIO_MIN", "8"))      # rischio minimo in punti (sotto: niente trade)

# --- costi e rischio ---
SPREAD_PUNTI = float(env("SPREAD_PUNTI", "1.5"))  # spread in punti, pagato una volta a operazione
RISCHIO_PCT = float(env("RISCHIO_PCT", "0.5"))    # rischio per operazione in % del capitale
ESCLUDI = {x for x in re.split(r"[\s;]+", env("ESCLUDI", "")) if x}   # date AAAA-MM-GG da saltare


# ------------------------------- DATI --------------------------------
def carica_yahoo():
    import yfinance as yf

    return yf.Ticker("^GDAXI").history(period="60d", interval="5m")


def _normalizza(df):
    """Porta un DataFrame Dukascopy (colonne varie) al formato Open/High/Low/Close/Volume, indice UTC."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    ren = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    df = df.rename(columns=ren)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    return df[~df.index.duplicated()].sort_index()


def carica_dukascopy(anni):
    """Prova in ordine: API nuova (v5+), API compat, API vecchia. Ritorna (df, errori)."""
    fine = datetime.now(timezone.utc)
    inizio = fine - timedelta(days=int(365 * anni))
    errori = []

    def pezzi(fetch_fn):
        out, a = [], inizio
        while a < fine:
            b = min(a + timedelta(days=60), fine)
            out.append(fetch_fn(a, b))
            a = b
        return pd.concat(out)

    # 1) API nuova
    try:
        import dukascopy_python as duka

        cands = []
        try:
            import dukascopy_python.instruments as ins
            for n in dir(ins):
                if not n.startswith("_") and "DEU" in n.upper() and "IDX" in n.upper():
                    cands.append(getattr(ins, n))
        except Exception as e:
            errori.append(f"instruments: {e!r}"[:80])
        cands.append("DEU.IDX/EUR")
        for strumento in cands:
            for valida in (True, False):
                try:
                    def f(a, b):
                        c = duka.fetch_candles(instrument=strumento, interval=5,
                                               time_unit=duka.TimeUnit.MINUTE,
                                               offer_side=duka.OfferSide.BID, start=a, end=b,
                                               version=1, validate_instrument_name=valida)
                        return duka.to_dataframe(list(c))
                    return _normalizza(pezzi(f)), errori
                except Exception as e:
                    errori.append(f"nuova {strumento!s:.14}/{valida}: {e!r}"[:110])
    except Exception as e:
        errori.append(f"nuova: {e!r}"[:110])

    # 2) API compat e 3) API vecchia
    for nome_mod in ("dukascopy_python.compat", "dukascopy_python"):
        try:
            import importlib
            mod = importlib.import_module(nome_mod)
            cands = []
            try:
                ins = importlib.import_module(nome_mod + ".instruments")
                for n in dir(ins):
                    if not n.startswith("_") and ("DEU" in n.upper() or "DAX" in n.upper()):
                        cands.append(getattr(ins, n))
            except Exception:
                pass
            cands.append("DEU.IDX/EUR")
            for strumento in cands:
                try:
                    def f(a, b):
                        return mod.fetch(strumento, mod.INTERVAL_MIN_5, mod.OFFER_SIDE_BID, a, b)
                    return _normalizza(pezzi(f)), errori
                except Exception as e:
                    errori.append(f"{nome_mod} {strumento!s:.14}: {e!r}"[:110])
        except Exception as e:
            errori.append(f"{nome_mod}: {e!r}"[:110])
    raise RuntimeError(" | ".join(errori[-4:]))


def carica_dati():
    nota = ""
    if FONTE == "dukascopy":
        try:
            df, _ = carica_dukascopy(ANNI)
            return df, f"Dukascopy DAX 40 (DEU.IDX/EUR), {ANNI:g} anni"
        except Exception as e:
            print("Dukascopy non disponibile:", repr(e))
            nota = f"Dukascopy non disponibile ({str(e)[:230]}), uso Yahoo. "
    df = carica_yahoo()
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(subset=["Close"])
    df.index = df.index.tz_convert("UTC")
    return df, nota + "Yahoo ^GDAXI, 60 giorni"


# ------------------------------- GIORNI -------------------------------
def prepara_giorni(df):
    """Per ogni giorno: array M5 (ora Roma) e misure dell'IB. Il regime si decide dopo (dipende dai parametri)."""
    local = df.index.tz_convert(FUSO)
    d = df.copy()
    d["data"] = local.date
    d["t"] = local.hour * 60 + local.minute
    storia, out = [], []
    for data, g in d.groupby("data"):
        g = g[(g["t"] >= IB_INI) & (g["t"] <= mm("17:40"))]
        if len(g) < 13:
            continue
        t = g["t"].values
        ib = (t >= IB_INI) & (t < IB_FIN)
        if ib.sum() < 10:
            continue
        o, h, l, c = (g[x].values.astype(float) for x in ("Open", "High", "Low", "Close"))
        v = g["Volume"].values.astype(float)
        w = v if np.nansum(v) > 0 else np.ones(len(v))
        w = np.nan_to_num(w, nan=0.0)
        vwap = np.cumsum((h + l + c) / 3 * w) / np.maximum(np.cumsum(w), 1e-9)
        ibh, ibl = h[ib].max(), l[ib].min()
        larg = ibh - ibl
        if larg <= 0:
            continue
        s = np.sign(c[ib] - vwap[ib])
        info = {
            "data": data, "t": t, "o": o, "h": h, "l": l, "c": c, "vwap": vwap,
            "ibh": ibh, "ibl": ibl, "mid": (ibh + ibl) / 2, "larg": larg,
            "idx": int(np.argmax(t >= IB_FIN)) if (t >= IB_FIN).any() else len(t),
            "rango": float(np.mean(np.array(storia[-STORIA_GIORNI:]) < larg)) if len(storia) >= STORIA_MIN else np.nan,
            "lato": float(np.mean(c[ib] > vwap[ib])),
            "att": int(np.sum(np.diff(s[s != 0]) != 0)),
            "pend": float((vwap[ib][-1] - vwap[ib][0]) / larg),
        }
        storia.append(larg)
        out.append(info)
    return out


def regime(x, P):
    if np.isnan(x["rango"]):
        return "NEUTRA"
    lato = x["lato"]
    if x["rango"] <= P["stretto"] and (lato >= P["lato_min"] or lato <= 1 - P["lato_min"]):
        su = lato >= 0.5
        if (su and x["pend"] >= P["pend_trend"]) or ((not su) and x["pend"] <= -P["pend_trend"]):
            return "TREND"
    if x["rango"] >= P["largo"] and x["att"] >= P["att_min"] and abs(x["pend"]) <= P["pend_piatta"]:
        return "RANGE"
    return "NEUTRA"


# ---------------------------- SETUP (lato long) ----------------------------
# Tutti i setup sono scritti per il lato LONG. Lo SHORT si ottiene invertendo i prezzi (segno meno).
def inverti(x):
    y = dict(x)
    y["o"], y["h"], y["l"], y["c"] = -x["o"], -x["l"], -x["h"], -x["c"]
    y["vwap"] = -x["vwap"]
    y["ibh"], y["ibl"], y["mid"] = -x["ibl"], -x["ibh"], -x["mid"]
    return y


def stop_trend(entry, x, P):
    if P["stop_modo"] == "ib_mid":
        return x["mid"]
    if P["stop_modo"] == "auto" and entry - x["ibl"] > P["rischio_max"]:
        return x["mid"]
    return x["ibl"]


def cerca_trend(x, P):
    """Breakout sopra IB high con accettazione. Ritorna dict o None."""
    t, o, h, l, c, vw = x["t"], x["o"], x["h"], x["l"], x["c"], x["vwap"]
    ibh = x["ibh"]
    n = len(t)
    b = None
    k = x["idx"]
    while k < n and t[k] <= P["ultimo_ingresso"]:
        if b is None:
            if c[k] > ibh:                   # candela M5 che chiude sopra IB high
                b, acc, conf_h, conf_i = k, 0, None, None
            k += 1
            continue
        # entrata sul massimo della candela di conferma (durante la candela)
        if conf_h is not None and k > conf_i and h[k] >= conf_h and P["entrata"] in ("conferma", "primo"):
            return {"k": k, "entry": max(conf_h, o[k]), "intra": True, "tipo": "trend-conferma"}
        if c[k] <= ibh:                      # rottura fallita: si riparte
            b = None
            continue
        if c[k] <= vw[k]:                    # il prezzo non resta sopra il VWAP
            acc, conf_h = 0, None
            k += 1
            continue
        # retest che tiene
        if l[k] <= ibh + P["toll_retest"] and c[k] > ibh and P["entrata"] in ("retest", "primo") and k + 1 < n:
            if t[k + 1] <= P["ultimo_ingresso"]:
                return {"k": k + 1, "entry": o[k + 1], "intra": False, "tipo": "trend-retest"}
        acc += 1
        if acc >= P["acc_candele"] and conf_h is None:
            conf_h, conf_i = h[k], k
        k += 1
    return None


def cerca_fade(x, P):
    """Fade long di IB low: rifiuto o rientro dentro l'IB. Ritorna dict o None."""
    t, o, h, l, c = x["t"], x["o"], x["h"], x["l"], x["c"]
    ibl = x["ibl"]
    n = len(t)
    exc_low, ultimo_sotto, sotto_consec = None, -99, 0
    k = x["idx"]
    while k < n - 1 and t[k] <= P["ultimo_ingresso"]:
        if l[k] <= ibl:
            exc_low = l[k] if exc_low is None else min(exc_low, l[k])
            if c[k] < ibl:
                ultimo_sotto = k
                sotto_consec += 1
                if sotto_consec >= 3:        # accettazione sotto il livello: niente fade
                    return None
            else:
                sotto_consec = 0
                rng = h[k] - l[k]
                coda = min(o[k], c[k]) - l[k]
                tipo = None
                if rng > 0 and coda / rng >= P["wick_min"]:
                    tipo = "fade-rifiuto"
                elif k - ultimo_sotto <= P["reingresso"]:
                    tipo = "fade-rientro"
                if tipo:
                    return {"k": k + 1, "entry": o[k + 1], "intra": False, "tipo": tipo,
                            "stop": exc_low - P["stop_buffer"]}
        else:
            sotto_consec = 0
        k += 1
    return None


# --------------------------- SIMULAZIONE TRADE ---------------------------
def simula_posizione(x, k0, entry, stop, tp1, tp2, inval, intra, P):
    t, o, h, l, c = x["t"], x["o"], x["h"], x["l"], x["c"]
    n = len(t)
    larg = x["larg"]
    pos, realizzato, tp1_fatto = 1.0, 0.0, False
    stop_att, hh = stop, entry
    motivo = "fine dati"
    for k in range(k0, n):
        if t[k] >= P["chiusura_finale"]:
            realizzato += pos * (o[k] - entry); pos = 0; motivo = "chiusura"; break
        if (not tp1_fatto) and t[k] >= P["time_stop"] and k > k0:
            realizzato += pos * (o[k] - entry); pos = 0; motivo = "time stop"; break
        if l[k] <= stop_att:
            ex = min(stop_att, o[k]) if k > k0 or not intra else stop_att
            realizzato += pos * (ex - entry); pos = 0
            motivo = "stop" if not tp1_fatto else "stop dopo TP1"; break
        if not (k == k0 and intra):
            if (not tp1_fatto) and h[k] >= tp1:
                px = max(tp1, o[k]) if k > k0 else tp1
                q = P["quota_tp1"]
                realizzato += q * (px - entry); pos = 1.0 - q; tp1_fatto = True
            if tp1_fatto and pos > 0 and h[k] >= tp2:
                realizzato += pos * (max(tp2, o[k]) - entry); pos = 0; motivo = "TP2"; break
        if P["inval"] and c[k] <= inval:
            realizzato += pos * (c[k] - entry); pos = 0; motivo = "invalidazione"; break
        if tp1_fatto:
            hh = max(hh, h[k])
            nuovo = hh - P["trail_mult"] * larg
            if P["sposta_be"]:
                nuovo = max(nuovo, entry)
            stop_att = max(stop_att, nuovo)
    if pos > 0:
        realizzato += pos * (c[-1] - entry)
    return realizzato, motivo, tp1_fatto


def trade_del_giorno(x, P):
    r = regime(x, P)
    if r == "NEUTRA":
        return r, None
    cand = []
    for lato, y in ((1, x), (-1, inverti(x))):
        if r == "TREND":
            s = cerca_trend(y, P)
            if s:
                s["stop"] = stop_trend(s["entry"], y, P)
                s["inval"] = y["ibh"]
                s["tp1"] = s["entry"] + P["tp1_mult"] * y["larg"]
                s["tp2"] = s["entry"] + P["tp2_mult"] * y["larg"]
        else:
            s = cerca_fade(y, P)
            if s:
                s["inval"] = y["ibl"]
                s["tp1"] = y["mid"]
                s["tp2"] = y["ibh"]
        if s:
            s["lato"], s["y"] = lato, y
            cand.append(s)
    if not cand:
        return r, None
    s = min(cand, key=lambda z: z["k"])              # il primo setup che scatta
    rischio = s["entry"] - s["stop"]
    if rischio < P["rischio_min"] or s["tp1"] <= s["entry"]:
        return r, None
    real, motivo, tp1_fatto = simula_posizione(s["y"], s["k"], s["entry"], s["stop"], s["tp1"], s["tp2"],
                                               s["inval"], s["intra"], P)
    pnl = real - SPREAD_PUNTI
    return r, {"data": x["data"], "regime": r, "tipo": s["tipo"], "lato": s["lato"],
               "rischio": rischio, "pnl": pnl, "R": pnl / rischio, "motivo": motivo, "tp1": tp1_fatto}


def parametri():
    return {"stretto": STRETTO, "largo": LARGO, "lato_min": LATO_MIN, "att_min": ATT_MIN,
            "pend_trend": PEND_TREND, "pend_piatta": PEND_PIATTA,
            "ultimo_ingresso": ULTIMO_INGRESSO, "time_stop": TIME_STOP, "chiusura_finale": CHIUSURA_FINALE,
            "acc_candele": ACC_CANDELE, "entrata": ENTRATA, "toll_retest": TOLL_RETEST,
            "stop_modo": STOP_MODO, "rischio_max": RISCHIO_MAX, "tp1_mult": TP1_MULT, "tp2_mult": TP2_MULT,
            "quota_tp1": QUOTA_TP1, "sposta_be": SPOSTA_BE, "trail_mult": TRAIL_MULT, "inval": INVAL,
            "wick_min": WICK_MIN, "reingresso": REINGRESSO, "stop_buffer": STOP_BUFFER,
            "rischio_min": RISCHIO_MIN}


# ------------------------------ BACKTEST ------------------------------
def esegui(giorni, P):
    trades, conteggio = [], {"TREND": 0, "RANGE": 0, "NEUTRA": 0}
    for x in giorni:
        if str(x["data"]) in ESCLUDI:
            continue
        r, tr = trade_del_giorno(x, P)
        conteggio[r] += 1
        if tr:
            trades.append(tr)
    return trades, conteggio


def stat(trades):
    R = np.array([t["R"] for t in trades])
    pos, neg = R[R > 0].sum(), -R[R <= 0].sum()
    pf = pos / neg if neg > 0 else float("inf")
    return R, pf


def riga(nome, trades):
    if not trades:
        return f"{nome}: nessuna operazione"
    R, pf = stat(trades)
    n = len(R)
    eq = np.concatenate([[0.0], np.cumsum(R)])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    quarti = " ".join(f"{q.sum():+.1f}" for q in np.array_split(R, 4)) if n >= 8 else "-"
    mot = {}
    for t in trades:
        mot[t["motivo"]] = mot.get(t["motivo"], 0) + 1
    mot_txt = ", ".join(f"{k} {v}" for k, v in sorted(mot.items(), key=lambda kv: -kv[1])[:4])
    tp1 = sum(t["tp1"] for t in trades)
    return (
        f"{nome}: {n} op | vinte {100 * (R > 0).mean():.0f}% | TP1 preso {100 * tp1 / n:.0f}% | "
        f"netto {R.sum():+.1f}R ({R.sum() * RISCHIO_PCT:+.1f}% capitale) | medio {R.mean():+.2f}R | "
        f"PF {pf:.2f} | calo max {dd:.1f}R | quarti: {quarti} | uscite: {mot_txt}"
    )


def intestazione(descr, giorni, conteggio):
    return [
        f"DAX IB. Dati: {descr}. {len(giorni)} giorni dal {giorni[0]['data']} al {giorni[-1]['data']}, "
        f"M5, fuso {FUSO}.",
        f"Regimi: TREND {conteggio['TREND']}, RANGE {conteggio['RANGE']}, NEUTRA {conteggio['NEUTRA']} giorni. "
        f"Spread {SPREAD_PUNTI:g} punti, rischio {RISCHIO_PCT:g}% per operazione, entrata {ENTRATA}, "
        f"conferma {ACC_CANDELE} candele, TP1 {TP1_MULT:g}x TP2 {TP2_MULT:g}x IB.",
    ]


def backtest():
    df, descr = carica_dati()
    giorni = prepara_giorni(df)
    if not giorni:
        notify("Backtest DAX IB", f"Nessun giorno utile nei dati ({descr}).")
        return
    P = parametri()
    trades, cont = esegui(giorni, P)
    righe = intestazione(descr, giorni, cont)
    righe.append(riga("TUTTE", trades))
    righe.append(riga("TREND (breakout)", [t for t in trades if t["regime"] == "TREND"]))
    righe.append(riga("RANGE (fade)", [t for t in trades if t["regime"] == "RANGE"]))
    for tipo in ("trend-conferma", "trend-retest", "fade-rifiuto", "fade-rientro"):
        sub = [t for t in trades if t["tipo"] == tipo]
        if sub:
            righe.append(riga("  " + tipo, sub))
    righe.append(riga("Solo long", [t for t in trades if t["lato"] == 1]))
    righe.append(riga("Solo short", [t for t in trades if t["lato"] == -1]))
    msg = "\n".join(righe)
    print(msg)
    notify("Backtest DAX IB", msg)


def riassunto(nome, risultati):
    if not risultati:
        return f"{nome}: nessuna combinazione con operazioni"
    nets = np.array([r[1] for r in risultati])
    pfs = np.array([r[2] for r in risultati])
    best = max(risultati, key=lambda r: r[1])
    worst = min(risultati, key=lambda r: r[1])
    return (
        f"{nome}: {len(risultati)} combinazioni | positive {int((nets > 0).sum())}/{len(nets)} | "
        f"netto mediano {np.median(nets):+.1f}R (min {nets.min():+.1f}, max {nets.max():+.1f}) | "
        f"PF mediano {np.median(pfs):.2f}\n"
        f"   peggiore: {worst[0]} ({worst[1]:+.1f}R, {worst[3]} op); migliore: {best[0]} ({best[1]:+.1f}R, {best[3]} op)"
    )


def scansione():
    df, descr = carica_dati()
    giorni = prepara_giorni(df)
    if not giorni:
        notify("Scansione DAX IB", f"Nessun giorno utile nei dati ({descr}).")
        return
    base = parametri()
    _, cont = esegui(giorni, base)

    def prova(P, etichetta, lista):
        tr, _ = esegui(giorni, P)
        if tr:
            R, pf = stat(tr)
            lista.append((etichetta, float(R.sum()), float(pf), len(tr)))

    ingresso, regimi = [], []
    for acc, tp1, wick in itertools.product((1, 2, 3), (0.75, 1.0, 1.25), (0.3, 0.5, 0.7)):
        P = dict(base, acc_candele=acc, tp1_mult=tp1, wick_min=wick)
        prova(P, f"acc {acc}, TP1 {tp1:g}x, coda {wick:g}", ingresso)
    for st, la in itertools.product((0.25, 0.35, 0.45), (0.55, 0.65, 0.75)):
        P = dict(base, stretto=st, largo=la)
        prova(P, f"stretto {st:g}, largo {la:g}", regimi)

    righe = intestazione(descr, giorni, cont)
    righe.append("Scansione di robustezza: un buon risultato resta positivo cambiando un poco i numeri.")
    righe.append(riassunto("Ingresso/uscita", ingresso))
    righe.append(riassunto("Soglie regime", regimi))
    tr, _ = esegui(giorni, base)
    righe.append(riga("Valori scelti", tr))
    msg = "\n".join(righe)
    print(msg)
    notify("Scansione DAX IB", msg)


# -------------------------------- MAPPA --------------------------------
def mappa(test=False):
    ora = datetime.now(ZoneInfo(FUSO))
    fine_ib = ora.replace(hour=IB_FIN // 60, minute=IB_FIN % 60, second=0, microsecond=0)
    if not test and (ora.weekday() > 4 or not (fine_ib <= ora < fine_ib + timedelta(minutes=55))):
        print("Fuori dall'orario della mappa:", ora)
        return
    df = carica_yahoo()
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(subset=["Close"])
    df.index = df.index.tz_convert("UTC")
    giorni = prepara_giorni(df)
    if not giorni or (not test and giorni[-1]["data"] != ora.date()):
        print("Dati di oggi non ancora disponibili")
        return
    x = giorni[-1]
    P = parametri()
    r = regime(x, P)
    ibh, ibl, mid, w = x["ibh"], x["ibl"], x["mid"], x["larg"]
    rg = "n.d." if np.isnan(x["rango"]) else f"{x['rango']:.2f}"
    base = (f"{'PROVA - ' if test else ''}DAX {x['data']}: IB {IB_INI // 60:02d}:{IB_INI % 60:02d}-"
            f"{IB_FIN // 60:02d}:{IB_FIN % 60:02d} high {ibh:.0f}, low {ibl:.0f}, mid {mid:.0f}, larghezza {w:.0f}. "
            f"Rango larghezza {rg}, VWAP {x['lato'] * 100:.0f}% sopra, pendenza {x['pend']:+.2f}, "
            f"attraversamenti {x['att']}. Regime: {r}.")
    if r == "TREND":
        piano = (f"Cerca solo BREAKOUT. Long: chiusura M5 sopra {ibh:.0f}, resta sopra {ACC_CANDELE} candele e sopra VWAP; "
                 f"stop {ibl:.0f}, TP1 entry+{TP1_MULT * w:.0f}, TP2 entry+{TP2_MULT * w:.0f}. "
                 f"Short: chiusura M5 sotto {ibl:.0f}; stop {ibh:.0f}. Time stop {TIME_STOP // 60}:{TIME_STOP % 60:02d}.")
    elif r == "RANGE":
        piano = (f"Cerca solo FADE. Long su rifiuto di {ibl:.0f} (stop pochi punti sotto il minimo), target {mid:.0f} poi {ibh:.0f}. "
                 f"Short su rifiuto di {ibh:.0f}, target {mid:.0f} poi {ibl:.0f}. Time stop {TIME_STOP // 60}:{TIME_STOP % 60:02d}.")
    else:
        piano = "NEUTRA: oggi niente trade."
    msg = base + "\n" + piano + "\nControlla sempre i livelli sul grafico Plus500 e i dati macro (BCE, CPI, NFP)."
    print(msg)
    notify(f"DAX IB: {r}", msg)


if __name__ == "__main__":
    if MODO == "mappa":
        mappa()
    elif MODO == "mappa_test":
        mappa(test=True)
    elif MODO == "scansione":
        scansione()
    else:
        backtest()
