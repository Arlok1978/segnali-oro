"""Scarica quotazioni storiche da Dukascopy e le salva in dati/NOME_Mxx.csv.

Parametri (variabili d'ambiente oppure testo chiave=valore in OPZIONI):
  SIMBOLO  strumento Dukascopy, per esempio DEU.IDX/EUR (DAX 40), XAU/USD (oro), EUR/USD
  TF       minuti per candela: 1, 5, 15 oppure 30
  ANNI     anni di storico
  NOME     nome del file (facoltativo)
Il file ha le colonne: datetime_utc, open, high, low, close, volume (orari in UTC).
"""
import importlib
import os
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from segnali_oro import notify

OPZ = {}
for _p in re.split(r"[\s,;]+", os.environ.get("OPZIONI", "").strip()):
    if "=" in _p:
        _k, _v = _p.split("=", 1)
        OPZ[_k.strip().lower()] = _v.strip()


def env(nome, default):
    return OPZ.get(nome.lower()) or os.environ.get(nome) or default


SIMBOLO = env("SIMBOLO", "DEU.IDX/EUR")
TF = int(env("TF", "15"))
ANNI = float(env("ANNI", "3"))
NOME = env("NOME", re.sub(r"[^A-Za-z0-9]+", "_", SIMBOLO).strip("_") + f"_M{TF}")


def normalizza(df):
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("UTC")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]]
    return df[~df.index.duplicated()].sort_index()


def scarica():
    fine = datetime.now(timezone.utc)
    inizio = fine - timedelta(days=int(365 * ANNI))
    chiave = re.sub(r"[^A-Z0-9]+", "_", SIMBOLO.upper()).strip("_")
    errori = []

    def pezzi(fetch_fn):
        out, a = [], inizio
        while a < fine:
            b = min(a + timedelta(days=60), fine)
            out.append(fetch_fn(a, b))
            print("scaricato fino a", b.date())
            a = b
        return pd.concat(out)

    def candidati(nome_modulo, prefisso_ok):
        c = []
        try:
            ins = importlib.import_module(nome_modulo)
            for n in dir(ins):
                if not n.startswith("_") and chiave in n.upper() and prefisso_ok(n):
                    c.append(getattr(ins, n))
        except Exception as e:
            errori.append(f"{nome_modulo}: {e!r}"[:80])
        c.append(SIMBOLO)
        return c

    # 1) API nuova (dukascopy-python 5 o successiva)
    try:
        import dukascopy_python as duka

        for strumento in candidati("dukascopy_python.instruments", lambda n: True):
            for valida in (True, False):
                try:
                    def f(a, b):
                        c = duka.fetch_candles(instrument=strumento, interval=TF,
                                               time_unit=duka.TimeUnit.MINUTE,
                                               offer_side=duka.OfferSide.BID, start=a, end=b,
                                               version=1, validate_instrument_name=valida)
                        return duka.to_dataframe(list(c))
                    return normalizza(pezzi(f))
                except Exception as e:
                    errori.append(f"nuova {strumento!s:.14}/{valida}: {e!r}"[:110])
    except Exception as e:
        errori.append(f"nuova: {e!r}"[:110])

    # 2) API compat e 3) API vecchia
    for nome_mod in ("dukascopy_python.compat", "dukascopy_python"):
        try:
            mod = importlib.import_module(nome_mod)
            for strumento in candidati(nome_mod + ".instruments", lambda n: True):
                try:
                    def f(a, b):
                        return mod.fetch(strumento, getattr(mod, f"INTERVAL_MIN_{TF}"),
                                         mod.OFFER_SIDE_BID, a, b)
                    return normalizza(pezzi(f))
                except Exception as e:
                    errori.append(f"{nome_mod} {strumento!s:.14}: {e!r}"[:110])
        except Exception as e:
            errori.append(f"{nome_mod}: {e!r}"[:110])
    raise RuntimeError(" | ".join(errori[-4:]))


def main():
    try:
        df = scarica()
    except Exception as e:
        msg = f"Download di {SIMBOLO} M{TF} non riuscito: {str(e)[:300]}"
        print(msg)
        notify("Dati: errore", msg)
        raise SystemExit(1)
    os.makedirs("dati", exist_ok=True)
    percorso = f"dati/{NOME}.csv"
    out = df.copy()
    out.index.name = "datetime_utc"
    out.to_csv(percorso, float_format="%.5f", date_format="%Y-%m-%d %H:%M:%S")
    kb = os.path.getsize(percorso) / 1024
    msg = (f"Dati pronti: {percorso}. {len(df)} candele M{TF} di {SIMBOLO}, "
           f"dal {df.index[0]:%Y-%m-%d} al {df.index[-1]:%Y-%m-%d} (orari UTC), {kb:.0f} KB. "
           f"Scaricalo da GitHub (cartella dati) e caricalo nella chat.")
    print(msg)
    notify("Dati scaricati", msg)


if __name__ == "__main__":
    main()
