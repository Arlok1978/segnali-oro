"""Scarica le candele a 5 minuti dell'S&P 500 da Yahoo Finance e le accumula in un CSV."""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

SIMBOLO = "^GSPC"  # indice S&P 500. Per il future (quasi 24 ore) usa "ES=F"
FILE = Path("dati/sp500_5m.csv")


def scarica():
    for tentativo in range(1, 4):
        try:
            df = yf.Ticker(SIMBOLO).history(period="60d", interval="5m", auto_adjust=False)
            if not df.empty:
                return df
            print(f"Tentativo {tentativo}: nessun dato")
        except Exception as errore:
            print(f"Tentativo {tentativo}: {errore}")
        time.sleep(30 * tentativo)
    sys.exit("Download fallito: Yahoo non ha restituito dati")


def main():
    df = scarica()[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "DataOra_UTC"
    # scarta la candela ancora in formazione
    df = df[df.index <= pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5)]

    if FILE.exists():
        vecchio = pd.read_csv(FILE, index_col="DataOra_UTC")
        vecchio.index = pd.to_datetime(vecchio.index, utc=True)
        df = pd.concat([vecchio, df])

    df = df[~df.index.duplicated(keep="last")].sort_index()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FILE)
    print(f"{len(df)} candele salvate, dal {df.index[0]} al {df.index[-1]}")


if __name__ == "__main__":
    main()
