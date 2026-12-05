import numpy as np
import pandas as pd
import yfinance as yf

from segnali_oro import notify, supertrend_dir, h4_trend

SYMBOL = "GC=F"
STOP_INIT = 15.0   # 1500 pips = 15 USD di prezzo
STOP_1H = 10.0     # 1000 pips dopo 4 candele (1 ora)
STOP_2H = 5.0      # 500 pips dopo 8 candele (2 ore)
SPREAD = 0.30      # costo per operazione in USD di prezzo (spread)
WARMUP = 60        # candele iniziali ignorate (indicatori da assestare)


def stop_distance(bars_held):
    if bars_held >= 8:
        return STOP_2H
    if bars_held >= 4:
        return STOP_1H
    return STOP_INIT


def build_signals(df):
    close = df["Close"]
    e9 = close.ewm(span=9, adjust=False).mean()
    e36 = close.ewm(span=36, adjust=False).mean()
    vol_ok = (df["Volume"] > df["Volume"].rolling(14).mean()).values
    st = np.array(supertrend_dir(df))
    up = ((e9.shift(1) <= e36.shift(1)) & (e9 > e36)).values
    dn = ((e9.shift(1) >= e36.shift(1)) & (e9 < e36)).values
    sig = np.zeros(len(df), dtype=int)
    sig[up & (st == 1) & vol_ok] = 1
    sig[dn & (st == -1) & vol_ok] = -1
    sig[:WARMUP] = 0
    return sig


def trend_by_bar(df):
    """Trend a 4 ore noto alla chiusura di ogni candela da 15 minuti (1, -1 oppure 0)."""
    t4 = h4_trend()
    closes = (df.index + pd.Timedelta(minutes=15)).tz_convert("UTC")
    return t4.reindex(closes, method="ffill").fillna(0).values


def apply_trend(sig, trend):
    ok = ((sig == 1) & (trend == 1)) | ((sig == -1) & (trend == -1))
    return np.where(ok, sig, 0)


def simulate(df, sig, mode):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    trades = []
    i = 0
    while i < n - 1:
        side = sig[i]
        if side == 0:
            i += 1
            continue
        start = i + 1                      # entra all'apertura della candela successiva
        entry = o[start]
        sl = entry - side * STOP_INIT
        exit_price = None
        j = start
        while j < n:
            # 1) lo stop in vigore all'inizio della candela viene colpito?
            if side == 1 and l[j] <= sl:
                exit_price = min(sl, o[j])
                break
            if side == -1 and h[j] >= sl:
                exit_price = max(sl, o[j])
                break
            # 2) aggiorna il trailing a fine candela
            if mode == "prudente":
                ref = c[j]
            else:
                ref = h[j] if side == 1 else l[j]
            new_sl = ref - side * stop_distance(j - start + 1)
            sl = max(sl, new_sl) if side == 1 else min(sl, new_sl)
            j += 1
        open_end = exit_price is None
        if open_end:
            exit_price = c[n - 1]
            j = n - 1
        pnl = side * (exit_price - entry) - SPREAD
        trades.append({
            "side": "BUY" if side == 1 else "SELL",
            "pnl": float(pnl),
            "bars": int(j - start + 1),
            "open_end": open_end,
        })
        i = j
    return trades


def summary(name, trades):
    if not trades:
        return f"{name}: nessuna operazione"
    p = np.array([t["pnl"] for t in trades])
    wins = p[p > 0]
    losses = p[p <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    eq = np.concatenate([[0.0], np.cumsum(p)])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    buys = sum(1 for t in trades if t["side"] == "BUY")
    sells = len(trades) - buys
    return (
        f"{name}: {len(p)} op ({buys} buy, {sells} sell) | "
        f"vinte {len(wins)} ({100 * len(wins) / len(p):.0f}%) | "
        f"netto {p.sum():+.1f}$ | medio {p.mean():+.2f}$ | "
        f"PF {pf:.2f} | calo max {dd:.1f}$"
    )


def main():
    df = yf.Ticker(SYMBOL).history(period="60d", interval="15m")
    df = df.dropna(subset=["Close"])
    df = df.iloc[:-1]  # scarta l'ultima candela, forse non chiusa
    if len(df) < 200:
        notify("Backtest oro", "Dati insufficienti per il backtest.")
        print("Dati insufficienti")
        return

    sig = build_signals(df)
    trend = trend_by_bar(df)
    sig_f = apply_trend(sig, trend)
    giorni = (df.index[-1] - df.index[0]).days
    lines = [
        f"Backtest oro M15 ({SYMBOL}): {len(df)} candele, circa {giorni} giorni.",
        f"USD per 0,01 lotti (1 oncia), spread {SPREAD:.2f}$ incluso.",
        f"Segnali: {int((sig != 0).sum())} senza filtro, {int((sig_f != 0).sum())} con filtro 4h "
        f"(media 200 a 4 ore).",
    ]
    for label, s in (("Senza filtro", sig), ("Con filtro 4h", sig_f)):
        for mode in ("prudente", "ottimistico"):
            lines.append(summary(f"{label} {mode}", simulate(df, s, mode)))
    lines.append("Prudente: trailing alla chiusura. Ottimistico: dal massimo/minimo.")
    msg = "\n".join(lines)
    print(msg)
    notify("Backtest strategia oro", msg)


if __name__ == "__main__":
    main()
