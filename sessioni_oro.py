import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import requests


STATE_FILE = Path(".github/signal_state.json")


def get_size_for_equity(equity: float) -> tuple[float, float]:
    """Restituisce (size_pct, notional_mult_a_leva_20x) per le fasce di capitale."""
    if equity < 100.0:
        return 34.0, 6.8
    if equity < 10000.0:
        return 75.0, 15.0
    if equity < 50000.0:
        return 50.0, 10.0
    return 34.0, 6.8


def send_ntfy(
    title: str,
    message: str,
    priority: str = "high",
    tags: str = "rotating_light,chart_with_upwards_trend",
) -> None:
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    server = os.environ.get("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/")

    if not topic:
        print("Errore: NTFY_TOPIC non configurato nei GitHub Secrets.", file=sys.stderr)
        sys.exit(1)

    url = f"{server}/{topic}"
    headers = {
        "Title": title,
        "Priority": priority,
        "Tags": tags,
    }
    resp = requests.post(url, data=message.encode("utf-8"), headers=headers, timeout=15)
    resp.raise_for_status()
    print(f"Alert segnale attivo inviato su {url} (HTTP {resp.status_code})")


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def evaluate_signal(now_it: datetime, simulate_signal: bool) -> dict | None:
    """
    Valuta se esiste un SEGNALE ATTIVO in questo istante.
    Ritorna un dizionario con i dettagli del segnale se attivo, oppure None se nessun segnale è attivo.
    Collega qui il tuo feed dati / calcolo EMA7, EMA30, EMA500, ATR% e filtri di asset/fascia.
    """
    if simulate_signal:
        return {
            "asset": "SP500 C2",
            "direction": "LONG",
            "regime": "CORE",
            "tp1_pct": 0.50,
            "sl1_pct": 0.35,
            "note": "Segnale simulato manualmente da workflow_dispatch",
        }

    hhmm = now_it.hour * 60 + now_it.minute
    month = now_it.month

    # Evita picchi di apertura NY 09:30-09:45 IT
    ny_spike_guard = (9 * 60 + 30) <= hhmm <= (9 * 60 + 45)
    if ny_spike_guard:
        return None

    # Finestre operative di riferimento (IT):
    # - DAX Mattina: 09:30-11:30
    # - DAX Pomeriggio: 16:00-18:00 (escluso ottobre m=10; novembre m=11 solo CORE)
    # - SP500 C2 Pomeriggio: 16:00-18:30 (chiusura EOD 21:50)
    in_dax_morn = (9 * 60 + 30) <= hhmm <= (11 * 60 + 30)
    in_dax_aft = (16 * 60) <= hhmm <= (18 * 60) and month != 10
    in_sp500_aft = (16 * 60) <= hhmm <= (18 * 60 + 30)

    if not (in_dax_morn or in_dax_aft or in_sp500_aft):
        return None

    # Placeholder per logica di segnale reale:
    # Quando colleghi i dati di mercato (es. close, ema7, ema30, ema500, atr_pct, vol, vol_ma80):
    # se scatta un incrocio valido + filtri, restituisci il dict del segnale attivo.
    # Finché non c'è un segnale vero o simulato, ritorna None (nessun avviso inviato).
    return None


def main() -> None:
    now_it = datetime.now(ZoneInfo("Europe/Rome"))
    equity = float(os.environ.get("ACCOUNT_EQUITY", "73.69"))
    simulate_signal = os.environ.get("SIMULATE_SIGNAL", "false").lower() == "true"

    signal = evaluate_signal(now_it, simulate_signal)
    state = load_state()

    if signal is None:
        # Azzera l'ultimo segnale se non c'è più un segnale attivo nella finestra corrente
        if state.get("last_signal_hash"):
            save_state({})
        print(f"[{now_it.strftime('%Y-%m-%d %H:%M')} IT] Nessun segnale attivo. Nessun alert inviato.")
        return

    # Identifica univocamente il segnale (asset + direzione + regime + data/ora blocco 5m)
    bucket_5m = now_it.strftime("%Y-%m-%d %H:") + f"{(now_it.minute // 5) * 5:02d}"
    raw_id = f"{signal['asset']}|{signal['direction']}|{signal['regime']}|{bucket_5m}"
    signal_hash = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]

    if state.get("last_signal_hash") == signal_hash and not simulate_signal:
        print(f"[{now_it.strftime('%H:%M')} IT] Segnale già notificato ({raw_id}). Nessun duplicato inviato.")
        return

    size_pct, mult_20x = get_size_for_equity(equity)
    title = f"SEGNALE ATTIVO: {signal['asset']} {signal['direction']} ({signal['regime']})"
    message = (
        f"Ora IT: {now_it.strftime('%d/%m/%Y %H:%M')}\n"
        f"Asset & Direzione: {signal['asset']} — {signal['direction']} [{signal['regime']}]\n"
        f"TP1 / SL1: {signal['tp1_pct']:.2f}% / {signal['sl1_pct']:.2f}%\n"
        f"Capitale: {equity:.2f} € | Size fascia: {size_pct:.0f}% ({mult_20x:.1f}x a leva 20x)\n"
        f"Gestione: lotto unico, al TP1 sposta stop a TP1 -/+ 0,2% verso TP2."
    )

    send_ntfy(title=title, message=message, priority="high", tags="rotating_light,rocket")
    save_state({"last_signal_hash": signal_hash, "last_signal_id": raw_id, "updated_at": now_it.isoformat()})


if __name__ == "__main__":
    main()
