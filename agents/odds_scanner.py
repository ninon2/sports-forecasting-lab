"""Détecteur d'écarts entre bookmakers — suivi FICTIF en temps réel (aucune mise n'est placée).

Hypothèse testée : les bookmakers français agréés proposent parfois une cote supérieure à la probabilité
« juste » estimée sur Pinnacle (marge retirée). Si c'est un vrai écart, la cote prise doit battre la
CLÔTURE Pinnacle : c'est le critère de décision, bien moins bruité que le gain.

Règle déclarée AVANT toute observation (14/11/2026) — ne pas modifier en cours de suivi :
- relevé « signal » chaque matin pour les matchs des 48 h suivantes ; relevé « clôture » ~10 min avant
  chaque coup d'envoi ;
- relevé « clôture » seulement pour les créneaux contenant un signal (économie de crédits) ;
- probabilité juste = cotes 1N2 Pinnacle, marge retirée proportionnellement ;
- signal si la MEILLEURE cote française vérifie p_juste × cote − 1 ≥ 3 % et cote ≤ 6 ; au plus un
  signal par match (la plus grande valeur) ; mise fictive 1 unité ;
- verdict après ≥ 150 signaux notés à la clôture : écart réel seulement si l'IC à 95 % de la valeur
  à la clôture (cote prise × p_juste_clôture − 1) est entièrement > 0.

    python -m agents.odds_scanner check     # vérifie la clé, les championnats et les bookmakers (≈ 1 crédit)
    python -m agents.odds_scanner tick      # lancé toutes les 10 min par le timer : relevés si nécessaire
    python -m agents.odds_scanner report    # note les signaux (clôture + résultats) -> reports/scanner/suivi.md
"""
from __future__ import annotations

import argparse
import calendar
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import ROOT

BASE = "https://api.the-odds-api.com/v4"
KEY_FILE = Path.home() / ".config" / "sports-ai-lab" / "oddsapi.key"
RAW = ROOT / "data" / "raw" / "the_odds_api"
OUT_DIR = ROOT / "reports" / "scanner"
STATE = OUT_DIR / "state.json"
QUOTES = OUT_DIR / "quotes.parquet"
SIGNALS = OUT_DIR / "signals.parquet"

SHARP = "pinnacle"
FRENCH = ["betclic_fr", "winamax_fr", "unibet_fr", "pmu_fr", "parionssport_fr", "netbet_fr"]
LEAGUES = {  # clé The Odds API -> code Football-Data (pour les résultats)
    "soccer_epl": "E0", "soccer_efl_champ": "E1", "soccer_spain_la_liga": "SP1",
    "soccer_spain_segunda_division": "SP2", "soccer_germany_bundesliga": "D1",
    "soccer_germany_bundesliga2": "D2", "soccer_italy_serie_a": "I1", "soccer_italy_serie_b": "I2",
    "soccer_france_ligue_one": "F1", "soccer_france_ligue_two": "F2",
}
RULE = {"min_value": 0.03, "max_odds": 6.0, "signal_hour_utc": 8, "signal_window_h": 48,
        "close_window_min": 15, "min_signals_for_verdict": 150, "monthly_credit_reserve": 25}
OUT = ("H", "D", "A")


# ----------------------------------------------------------------------------- API
def _key() -> str:
    if not KEY_FILE.exists():
        raise SystemExit(f"Clé absente : la mettre dans {KEY_FILE} (chmod 600).")
    return KEY_FILE.read_text().strip()


def api(path: str, **params) -> tuple[object, dict]:
    params["apiKey"] = _key()
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(urllib.request.Request(url), timeout=30) as r:
        headers = {k.lower(): v for k, v in r.headers.items()}
        return json.load(r), headers


def fetch_odds(sport: str, kind: str, now: datetime) -> tuple[list, dict]:
    """1 crédit par appel (1 marché, ≤ 10 bookmakers). Réponse brute archivée telle quelle."""
    body, h = api(f"sports/{sport}/odds", bookmakers=",".join([SHARP] + FRENCH), markets="h2h",
                  oddsFormat="decimal", dateFormat="iso")
    d = RAW / now.strftime("%Y/%m/%d")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sport}_{now.strftime('%H%M%S')}_{kind}.json").write_text(
        json.dumps({"fetched_at": now.isoformat(), "kind": kind, "headers": h, "data": body}))
    return body, h


# ----------------------------------------------------------------------------- calculs (purs, testés)
def quotes_from_events(events: list, fetched_at: datetime, kind: str) -> pd.DataFrame:
    """Une ligne par (match, bookmaker) avec les cotes 1/N/2."""
    rows = []
    for e in events:
        for b in e.get("bookmakers", []):
            m = next((m for m in b.get("markets", []) if m["key"] == "h2h"), None)
            if not m:
                continue
            price = {o["name"]: o["price"] for o in m["outcomes"]}
            odds = [price.get(e["home_team"]), price.get("Draw"), price.get(e["away_team"])]
            if any(x is None for x in odds):
                continue
            rows.append({"event_id": e["id"], "sport": e["sport_key"], "commence_time": e["commence_time"],
                         "home_team": e["home_team"], "away_team": e["away_team"], "bookmaker": b["key"],
                         "book_last_update": m.get("last_update") or b.get("last_update"),
                         "fetched_at": fetched_at.isoformat(), "kind": kind,
                         "odds_H": odds[0], "odds_D": odds[1], "odds_A": odds[2]})
    return pd.DataFrame(rows)


def fair_probs(odds: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=-1, keepdims=True)


def detect_signals(q: pd.DataFrame, rule: dict = RULE) -> pd.DataFrame:
    """Signaux d'un relevé : meilleure cote française vs probabilité juste Pinnacle."""
    out = []
    for eid, g in q.groupby("event_id"):
        sharp = g[g["bookmaker"] == SHARP]
        fr = g[g["bookmaker"].isin(FRENCH)]
        if sharp.empty or fr.empty:
            continue
        p = fair_probs(sharp[[f"odds_{o}" for o in OUT]].to_numpy()[0])
        best = None
        for i, o in enumerate(OUT):
            j = fr[f"odds_{o}"].idxmax()
            odds = float(fr.loc[j, f"odds_{o}"])
            value = p[i] * odds - 1
            if value >= rule["min_value"] and odds <= rule["max_odds"] and (best is None or value > best["value"]):
                r = g.iloc[0]
                best = {"event_id": eid, "sport": r["sport"], "commence_time": r["commence_time"],
                        "home_team": r["home_team"], "away_team": r["away_team"], "signal_at": r["fetched_at"],
                        "outcome": o, "bookmaker": fr.loc[j, "bookmaker"], "odds": odds, "p_fair": float(p[i]),
                        "value": float(value), "pinnacle_odds": float(sharp[f"odds_{o}"].iloc[0])}
        if best:
            out.append(best)
    return pd.DataFrame(out)


def closing_value(signals: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Valeur à la clôture : cote prise × p_juste(Pinnacle, dernier relevé avant le coup d'envoi) − 1."""
    s = signals.copy()
    close = quotes[(quotes["bookmaker"] == SHARP)].copy()
    close = close[pd.to_datetime(close["fetched_at"]) < pd.to_datetime(close["commence_time"])]
    close = close.sort_values("fetched_at").drop_duplicates("event_id", keep="last").set_index("event_id")
    s["close_fetched_at"] = s["event_id"].map(close["fetched_at"])
    s["p_close"] = np.nan
    for idx, r in s.iterrows():
        if r["event_id"] in close.index and close.loc[r["event_id"], "kind"] == "close":
            p = fair_probs(close.loc[r["event_id"], [f"odds_{o}" for o in OUT]].to_numpy(dtype=float))
            s.loc[idx, "p_close"] = p[OUT.index(r["outcome"])]
    s["clv"] = s["odds"] * s["p_close"] - 1
    return s


def match_results(signals: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Résultat (H/D/A) par signal : même championnat, même jour UTC, noms d'équipes les plus proches."""
    def sim(a, b):
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    res = {}
    h = history.copy()
    h["day"] = pd.to_datetime(h["kickoff_utc"]).dt.tz_convert("UTC").dt.date
    for idx, r in signals.iterrows():
        day = pd.Timestamp(r["commence_time"]).tz_convert("UTC").date()
        cand = h[(h["league"] == LEAGUES.get(r["sport"])) & (h["day"] == day)]
        if cand.empty:
            continue
        scores = cand.apply(lambda c: sim(c["home_team"], r["home_team"]) + sim(c["away_team"], r["away_team"]), axis=1)
        if scores.max() >= 1.0:                       # au moins ~50 % de ressemblance en moyenne
            res[idx] = cand.loc[scores.idxmax(), "result"]
    return pd.Series(res, dtype=object)


def verdict(s: pd.DataFrame, rule: dict = RULE, n_boot: int = 4000, seed: int = 0) -> dict:
    c = s["clv"].dropna().to_numpy()
    n = len(c)
    if n == 0:
        return {"code": "insufficient", "n": 0, "label": f"aucun signal noté à la clôture (0/{rule['min_signals_for_verdict']})"}
    rng = np.random.default_rng(seed)
    boot = rng.choice(c, (n_boot, n)).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    ci = f"{c.mean():+.2%} [IC {lo:+.2%} ; {hi:+.2%}]"
    if n < rule["min_signals_for_verdict"]:
        code, label = "insufficient", f"échantillon insuffisant ({n}/{rule['min_signals_for_verdict']}) — valeur à la clôture {ci}"
    elif lo > 0:
        code, label = "real_gap", f"ÉCART RÉEL : les prix pris battent la clôture Pinnacle {ci}"
    else:
        code, label = "no_gap", f"aucun écart démontré sur {n} signaux {ci}"
    return {"code": code, "n": n, "clv_mean": float(c.mean()), "ci_low": float(lo), "ci_high": float(hi), "label": label}


# ----------------------------------------------------------------------------- planification
def _load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"events": {}, "signal_days": {}, "closed_slots": []}


def _append(path: Path, df: pd.DataFrame) -> None:
    if df.empty:
        return
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    df.to_parquet(path, index=False)


def refresh_events(state: dict, now: datetime, log) -> None:
    """Liste des matchs à venir : endpoint /events, gratuit (ne consomme pas de crédit)."""
    last = state.get("events_refreshed_at")
    if last and now - datetime.fromisoformat(last) < timedelta(hours=3):
        return
    ok = 0
    for sport in LEAGUES:
        try:
            body, _ = api(f"sports/{sport}/events", dateFormat="iso")
        except Exception as exc:                      # championnat hors saison, etc.
            log(f"[scanner] {sport} : événements indisponibles ({exc})")
            continue
        state["events"][sport] = [e["commence_time"] for e in body]
        ok += 1
    if ok:                                            # coupure réseau : on réessaie au prochain tick
        state["events_refreshed_at"] = now.isoformat()


def credits_ok(state: dict, now: datetime, needed: int = 1) -> bool:
    rem = state.get("remaining")
    if rem is None:
        return True
    days_left = calendar.monthrange(now.year, now.month)[1] - now.day + 1
    return rem - needed >= RULE["monthly_credit_reserve"] * min(1.0, days_left / 30)


def tick(now: datetime | None = None, log=print) -> None:
    now = now or datetime.now(timezone.utc)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_state()
    refresh_events(state, now, log)
    today = now.date().isoformat()
    jobs = []
    signalled = set()
    if SIGNALS.exists():
        sg = pd.read_parquet(SIGNALS)
        signalled = {(r.sport, pd.Timestamp(r.commence_time)) for r in sg.itertuples()}
    for sport, times in state["events"].items():
        ts = sorted(pd.Timestamp(t).to_pydatetime() for t in times)
        # 1) relevé « signal » : une fois par jour après l'heure fixée, s'il y a un match dans les 48 h
        if now.hour >= RULE["signal_hour_utc"] and state["signal_days"].get(sport) != today \
                and any(now < t <= now + timedelta(hours=RULE["signal_window_h"]) for t in ts):
            jobs.append((sport, "signal", None))
        # 2) relevé « clôture » : un par créneau de coup d'envoi, dans les 15 dernières minutes
        for t in ts:
            slot = f"{sport}|{t.isoformat()}"
            if now < t <= now + timedelta(minutes=RULE["close_window_min"]) and slot not in state["closed_slots"] \
                    and (sport, pd.Timestamp(t)) in signalled:   # clôture utile seulement s'il y a un signal
                jobs.append((sport, "close", slot))
                break
    for sport, kind, slot in jobs:
        if not credits_ok(state, now):
            log(f"[scanner] crédits insuffisants, relevé {kind} {sport} sauté")
            continue
        events, h = fetch_odds(sport, kind, now)
        state["remaining"] = int(float(h.get("x-requests-remaining", state.get("remaining") or 0)))
        q = quotes_from_events(events, now, kind)
        _append(QUOTES, q)
        msg = f"[scanner] {now:%Y-%m-%d %H:%M} {kind} {sport} : {q['event_id'].nunique() if len(q) else 0} matchs"
        if kind == "signal":
            state["signal_days"][sport] = today
            if len(q):
                ct = pd.to_datetime(q["commence_time"])
                window = (ct > pd.Timestamp(now)) & (ct <= pd.Timestamp(now + timedelta(hours=RULE["signal_window_h"])))
                sig = detect_signals(q[window])
            else:
                sig = pd.DataFrame()
            if len(sig):
                done = set(pd.read_parquet(SIGNALS)["event_id"]) if SIGNALS.exists() else set()
                sig = sig[~sig["event_id"].isin(done)]   # un seul signal par match : le premier
                _append(SIGNALS, sig)
            msg += f", {len(sig)} signaux"
        else:
            state["closed_slots"].append(slot)
        log(msg + f" (crédits restants : {state['remaining']})")
    state["closed_slots"] = state["closed_slots"][-2000:]
    STATE.write_text(json.dumps(state, indent=1))


# ----------------------------------------------------------------------------- rapport
def report(log=print) -> dict | None:
    if not SIGNALS.exists():
        log("[scanner] aucun signal enregistré pour l'instant")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "suivi.md").write_text("# Détecteur d'écarts — suivi fictif\n\nAucune mise réelle. À ce jour, "
                                          "aucun signal : aucune cote française ne remplit la règle déclarée.\n")
        return verdict(pd.DataFrame({"clv": []}))
    s = closing_value(pd.read_parquet(SIGNALS), pd.read_parquet(QUOTES))
    try:
        from agents.live import load_history
        from core.config import load_config
        hist = load_history(load_config("configs/live.yaml"), offline=False, log=lambda *_: None)
        hist = hist[hist["result_status"] == "observed"]
        s["result"] = match_results(s, hist)
    except Exception as exc:
        log(f"[scanner] résultats indisponibles ({exc})")
        s["result"] = None
    s["pnl"] = np.where(s["result"].isna(), np.nan, np.where(s["result"] == s["outcome"], s["odds"] - 1, -1.0))
    v = verdict(s)
    settled = s["pnl"].dropna()
    lines = ["# Détecteur d'écarts — suivi fictif", "", "Aucune mise réelle. Règle déclarée le 14/11/2026 "
             f"(valeur ≥ {RULE['min_value']:.0%} vs Pinnacle sans marge, cote ≤ {RULE['max_odds']}).", "",
             f"**Statut : {v['label']}**", "",
             f"- Signaux : {len(s)} ; notés à la clôture : {v['n']} ; résultats connus : {len(settled)}",
             f"- Gain fictif (1 unité par signal) : {settled.sum():+.2f} u, rendement "
             f"{(settled.mean() if len(settled) else float('nan')):+.1%} (très bruité : le critère est la clôture)", "",
             "| Coup d'envoi | Match | Pari | Bookmaker | Cote | p juste | Valeur | Valeur clôture | Résultat |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.sort_values("commence_time", ascending=False).head(60).iterrows():
        lines.append(f"| {r['commence_time'][:16]} | {r['home_team']} – {r['away_team']} | {r['outcome']} | "
                     f"{r['bookmaker']} | {r['odds']:.2f} | {r['p_fair']:.1%} | {r['value']:+.1%} | "
                     f"{'n/d' if pd.isna(r['clv']) else f'{r.clv:+.1%}'} | {r['result'] or 'en attente'} |")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "suivi.md").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "verdict.json").write_text(json.dumps(v, indent=1, ensure_ascii=False))
    log(f"[scanner] {v['label']}")
    return v


def check(log=print) -> int:
    sports, h = api("sports")                         # gratuit
    active = {s["key"] for s in sports}
    log(f"[scanner] clé valide — crédits restants : {h.get('x-requests-remaining')} (utilisés : {h.get('x-requests-used')})")
    for k, code in LEAGUES.items():
        log(f"  {k:32s} ({code}) : {'actif' if k in active else 'ABSENT / hors saison'}")
    sport = next((k for k in LEAGUES if k in active), None)
    if sport:
        events, h = fetch_odds(sport, "check", datetime.now(timezone.utc))
        books = sorted({b["key"] for e in events for b in e.get("bookmakers", [])})
        log(f"[scanner] {sport} : {len(events)} matchs ; bookmakers présents : {', '.join(books) or 'aucun'}")
        missing = [b for b in [SHARP] + FRENCH if b not in books]
        if SHARP in missing:
            log("[scanner] ATTENTION : Pinnacle absent — la référence « juste » n'est pas disponible avec cette offre")
        if missing:
            log(f"[scanner] absents : {', '.join(missing)}")
        log(f"[scanner] crédits restants : {h.get('x-requests-remaining')}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Détecteur d'écarts entre bookmakers (suivi fictif)")
    ap.add_argument("command", choices=["check", "tick", "report"])
    a = ap.parse_args(argv)
    if a.command == "check":
        return check()
    if a.command == "tick":
        tick()
        return 0
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
