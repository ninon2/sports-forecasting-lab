"""Ticket Loto Foot 7 : recalcul avec les cotes Pinnacle et la répartition du moment (aucune mise n'est placée).

    python -m agents.lf7_ticket 4980 --previous 1211111,1222121 --count 8 [--notify] [--archive]
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher

import numpy as np

from agents import lotofoot as F
from agents import odds_scanner as O

SPORTS = ("soccer_saudi_arabia_pro_league", "soccer_australia_aleague", "soccer_epl")
OUT = F.OUT_DIR / "ticket_lf7.md"
RES = np.array(list(itertools.product(range(3), repeat=7)))
ERR = (RES[:, None, :] != RES[None, :, :]).sum(axis=2)


def sharp_probs(events: list[dict]) -> np.ndarray:
    now, found = datetime.now(timezone.utc), []
    for sport in SPORTS:
        found += O.fetch_odds(sport, "lotofoot", now)[0]

    def sim(a, b):
        return SequenceMatcher(None, a.lower().replace("-", " "), b.lower().replace("-", " ")).ratio()
    out = []
    for e in events:
        h, a = e["opponents"]
        m = max(found, key=lambda m: min(sim(h, m["home_team"]), sim(a, m["away_team"])))
        same_day = m["commence_time"][:10] == e["startDate"][:10]
        book = next((b for b in m["bookmakers"] if b["key"] == O.SHARP), None)
        if min(sim(h, m["home_team"]), sim(a, m["away_team"])) < 0.5 or not same_day or not book:
            raise ValueError(f"cote Pinnacle introuvable pour {h} – {a}")
        o = {x["name"]: x["price"] for x in book["markets"][0]["outcomes"]}
        out.append(F.fair([o[m["home_team"]], o["Draw"], o[m["away_team"]]]))
    return np.array(out)


def evaluate(p, fdj, q, stakes: float, jackpot: float):
    """(pire valeur, valeur centrale) par colonne, et fonction donnant P(gain net) et valeur d'un ticket."""
    idx = np.arange(7)
    prob = {k: x[idx, RES].prod(axis=1) for k, x in {"pinnacle": p, "fdj": fdj, "mid": (p + q) / 2}.items()}
    pay = {}
    for name, crowd in (("crowd", F.CROWD), ("indep", F.INDEPENDENT)):
        share = sum(w * (q ** a / (q ** a).sum(axis=1, keepdims=True))[idx, RES].prod(axis=1) for w, a in crowd)
        for f in (0.8, 1.0, 1.25):
            pool = F.pools(7, stakes * f, jackpot)
            ranks = [F.shared(pool[k], stakes * f * ((ERR == k) * share[None, :]).sum(axis=1)) for k in (0, 1)]
            pay[name, f] = np.where(ERR == 0, ranks[0][:, None], 0) + np.where(ERR == 1, ranks[1][:, None], 0)
    ev = {(a, b): prob[a] @ pay[b] for a in prob for b in pay}
    worst, central = np.min(list(ev.values()), axis=0), ev["pinnacle", ("crowd", 1.0)]

    def ticket(cols):
        net = {b: pay[b][:, cols].sum(axis=1) - len(cols) for b in pay}
        wins = [prob[a] @ (net[b] > 0) for a in prob for b in pay]
        vals = [prob[a] @ net[b] / len(cols) + 1 for a in prob for b in pay]
        c = net["crowd", 1.0]
        return {"p_low": min(wins), "p": prob["pinnacle"] @ (c > 0), "low": min(vals), "value": prob["pinnacle"] @ c / len(cols) + 1}
    return worst, central, prob["pinnacle"], ticket


def choose(worst, prob, count: int) -> list[int]:
    """Colonnes de valeur ≥ 1 dans tous les scénarios, choisies pour couvrir le plus de résultats probables."""
    cand, out, cov = np.where(worst >= 1)[0], [], np.zeros(len(RES), bool)
    for _ in range(min(count, len(cand))):
        best = max((c for c in cand if c not in out), key=lambda c: prob @ ((ERR[:, c] <= 1) & ~cov) + 1e-3 * worst[c])
        out.append(int(best))
        cov |= ERR[:, best] <= 1
    return out


def run(draw: int, previous: list[str], count: int, save: bool) -> str:
    g = next((g for g in F.open_grids() if g["product"]["numberEvents"] == 7 and g["internalDrawNumber"] == draw), None)
    if g is None:
        raise ValueError(f"grille LF7 {draw} fermée ou introuvable")
    q = np.array([[{o["label"]: o["percentagePlayed"] for o in e["outcomes"]}[s] for s in F.SIGNS] for e in g["events"]], float)
    q = np.maximum(q, 0.5)
    q /= q.sum(axis=1, keepdims=True)
    odds = F.odds_for({e["eventId"] for e in g["events"]})
    fdj, p = np.array([F.fair(odds[e["eventId"]]) for e in g["events"]]), sharp_probs(g["events"])
    if not F.shares_settled(p, q):
        raise ValueError("répartition des joueurs inexploitable")
    jackpot = float(g["jackpot"]["amount"] or 0)
    import pandas as pd
    worst, central, prob, ticket = evaluate(p, fdj, q, F.expected_stakes(pd.read_parquet(F.HISTORY), 7, jackpot), jackpot)
    code = {F.signs(c): i for i, c in enumerate(RES)}
    old, new = [code[c] for c in previous], choose(worst, prob, count)
    a, b = ticket(old) if old else None, ticket(new) if new else None
    if not new:
        verdict, cols = "NE PAS JOUER : plus aucune colonne ne vaut sa mise dans tous les scénarios.", []
    elif a and a["low"] >= 1 and a["p_low"] >= b["p_low"] - 0.02:
        verdict, cols = "Ticket INCHANGÉ : le ticket prévu reste valable.", old
    else:
        verdict, cols = "Ticket MODIFIÉ : jouer les colonnes ci-dessous à la place.", new
    out = [f"# Loto Foot 7 n° {g['gridNumber']} — {datetime.now():%d/%m/%Y %H:%M}", "", f"**{verdict}**", ""]
    if cols:
        t = ticket(cols)
        out += [f"Mise {len(cols)} € ; chance de gain net {t['p_low']:.0%} à {t['p']:.0%} ; valeur estimée {t['low']:.2f} à {t['value']:.2f} € par € "
                "(théorique, non démontrée).", "", "| Match | " + " | ".join("ABCDEFGHIJKLMNOPQRST"[:len(cols)]) + " |", "|---" * (len(cols) + 1) + "|"]
        out += [f"| {' – '.join(e['opponents'])} | " + " | ".join(F.SIGNS[RES[c][i]] for c in cols) + " |" for i, e in enumerate(g["events"])]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    if save:
        now = datetime.now(timezone.utc).isoformat()
        F.archive([{"key": f"7-{draw}", "close": g["endValidationDate"], "taken_at": now, "kind": f"final-{i}", "col": F.signs(RES[c]),
                    "ev": float(central[c]), "data": json.dumps({"p": p.tolist(), "q": q.tolist()})} for i, c in enumerate(cols, 1)])
    return verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("draw", type=int)
    ap.add_argument("--previous", default="")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--archive", action="store_true")
    a = ap.parse_args(argv)
    ok, msg = False, ""
    for wait in (0, 120, 240):
        time.sleep(wait)
        try:
            msg, ok = run(a.draw, [c for c in a.previous.split(",") if c], a.count, a.archive), True
            break
        except Exception as exc:
            msg = f"Actualisation impossible ({exc}). Ticket non vérifié."
            if not a.notify:
                break
    if not ok:
        OUT.write_text(f"# Loto Foot 7 — {datetime.now():%d/%m/%Y %H:%M}\n\n**{msg}**\n", encoding="utf-8")
    print(msg)
    if a.notify:
        subprocess.run(["notify-send", "-u", "critical", "Loto Foot 7", f"{msg}\nDétail : {OUT}"], check=False)
        if ok:
            subprocess.run(["xdg-open", str(OUT)], check=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
