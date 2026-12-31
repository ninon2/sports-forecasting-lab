"""Loto Foot 7, 8, 12, 15 : quelles issues le public délaisse-t-il par rapport à leur vraie probabilité ?

    python -m agents.lotofoot         # grilles ouvertes -> reports/lotofoot/rapport.md + suivi prospectif

Jeu de partage : 70 % des mises sont redistribuées entre les gagnants. Une colonne vaut donc plus quand elle est
probable ET peu jouée. FDJ publie la répartition des joueurs ; la probabilité est estimée sur ses cotes 1/N/2.
La valeur calculée est THÉORIQUE : FDJ efface la répartition des grilles passées, la stratégie n'a donc pas pu être
rejouée. Chaque conseil est archivé avant la clôture puis noté : seul ce suivi fera preuve. Aucune mise n'est placée.
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations, product

import numpy as np
import pandas as pd

from core.config import ROOT

BASE = "https://www.pointdevente.parionssport.fdj.fr"
RAW = ROOT / "data" / "raw" / "lotofoot"
HISTORY = RAW / "history.parquet"
ARCHIVE = RAW / "archive.parquet"
OUT_DIR = ROOT / "reports" / "lotofoot"
SIGNS = ("1", "N", "2")
SHARES = {7: [.45, .55], 8: [.45, .55], 12: [.4, .2, .2, .2], 15: [.4, .2, .2, .2]}   # règlement, art. 10.1
PAYOUT = 0.70                                                                         # règlement, art. 7.6
RESULT = {"firstOpponentWinner": "1", "draw": "N", "secondOpponentWinner": "2"}
MIN_SETTLED = 150
INDEPENDENT = ((1.0, 1.0),)
# Deux types de joueurs (poids, exposant sur la répartition publiée) : 40 % suivent fortement les favoris. Ajusté sur le
# nombre réel de gagnants de 34 grilles de nov.-déc. 2026 ; un public « indépendant » en sous-estime le partage
# (1,5 à 1,9 fois plus de gagnants que prévu quand les favoris passent).
CROWD = ((0.6, 0.61), (0.4, 1.83))


# ----------------------------------------------------------------------------- calculs
def fair(odds) -> np.ndarray:
    """Probabilités sans marge (méthode « power », qui corrige le biais favori / outsider)."""
    inv, lo, hi = 1 / np.asarray(odds, dtype=float), 0.2, 5.0
    for _ in range(60):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if (inv ** k).sum() > 1 else (lo, k)
    p = inv ** k
    return p / p.sum()


def shared(pool, others):
    """Part moyenne d'un gagnant quand le nombre d'autres gagnants suit une loi de Poisson."""
    lam = np.maximum(np.asarray(others, dtype=float), 1e-12)
    return pool * -np.expm1(-lam) / lam


def pools(game: int, stakes: float, jackpot: float) -> np.ndarray:
    out = PAYOUT * stakes * np.array(SHARES[game])
    out[0] = max(out[0], jackpot)                       # gain minimum garanti au rang 1
    return out


def _outcomes(col: tuple, max_err: int) -> list[np.ndarray]:
    """Tous les résultats possibles à 0, 1, ... max_err erreurs de la colonne."""
    n, out = len(col), []
    for k in range(max_err + 1):
        rows = []
        for pos in combinations(range(n), k):
            for shift in product((1, 2), repeat=k):
                r = list(col)
                for i, s in zip(pos, shift):
                    r[i] = (r[i] + s) % 3
                rows.append(r)
        out.append(np.array(rows))
    return out


def column_value(p: np.ndarray, q: np.ndarray, col, pool: np.ndarray, stakes: float,
                 crowd=INDEPENDENT) -> dict:
    """Valeur moyenne d'une colonne à 1 € : p = probabilités réelles, q = part des joueurs (N x 3).
    Énumération exacte ; `crowd` décrit les types de joueurs, chacun choisissant ses matchs indépendamment."""
    groups = [(w, q ** a / (q ** a).sum(axis=1, keepdims=True)) for w, a in crowd]
    n, ranks, win = len(col), [], []
    for k, rows in enumerate(_outcomes(tuple(col), len(pool) - 1)):
        idx = np.arange(n)
        prob, winners = p[idx, rows].prod(axis=1), 0.0
        for w, qg in groups:
            hit, dist = qg[idx, rows], np.zeros((len(rows), k + 1))     # part des joueurs ayant exactement 0..k erreurs
            dist[:, 0] = 1
            for i in range(n):
                miss = 1 - hit[:, i]
                for e in range(k, 0, -1):
                    dist[:, e] = dist[:, e] * hit[:, i] + dist[:, e - 1] * miss
                dist[:, 0] *= hit[:, i]
            winners = winners + w * dist[:, k]
        ranks.append(float((prob * shared(pool[k], stakes * winners)).sum()))
        win.append(float(prob.sum()))
    return {"col": list(map(int, col)), "ev": sum(ranks), "ev_no_first": sum(ranks[1:]),
            "p_win": sum(win), "p_first": win[0]}


def best_columns(p, q, pool, stakes, count: int = 3, min_p_win: float = 0.5, crowd=INDEPENDENT) -> list[dict]:
    """Recherche locale depuis la colonne des favoris. `min_p_win` : part minimale conservée de la probabilité
    de toucher un rang avec les favoris (évite les colonnes de pur outsider)."""
    seen: dict[tuple, dict] = {}

    def value(c):
        if c not in seen:
            seen[c] = column_value(p, q, c, pool, stakes, crowd)
        return seen[c]
    cur = tuple(int(x) for x in p.argmax(axis=1))
    floor = min_p_win * value(cur)["p_win"]
    while True:
        near = [cur[:i] + ((cur[i] + s) % 3,) + cur[i + 1:] for i in range(len(cur)) for s in (1, 2)]
        ok = [c for c in near if value(c)["p_win"] >= floor]
        nxt = max(ok, key=lambda c: seen[c]["ev"], default=cur)
        if seen[nxt]["ev"] <= seen[cur]["ev"] + 1e-9:
            break
        cur = nxt
    return sorted((v for v in seen.values() if v["p_win"] >= floor), key=lambda v: -v["ev"])[:count]


def assess(p, q, col, pool, stakes) -> dict:
    """Valeur théorique (cotes justes, public ajusté) et valeur prudente : la plus basse des quatre scénarios
    {cotes justes, vérité à mi-chemin du public} x {public ajusté, public indépendant}."""
    v = column_value(p, q, col, pool, stakes, CROWD)
    v["ev_prudent"] = min([v["ev"], column_value(p, q, col, pool, stakes)["ev"]]
                          + [column_value((p + q) / 2, q, col, pool, stakes, c)["ev"] for c in (CROWD, INDEPENDENT)])
    return v


def p_any_win(p, cols, max_err: int, n: int = 100_000, seed: int = 0) -> float:
    """Chance qu'au moins une des colonnes jouées touche un rang (simulation)."""
    p = np.asarray(p, dtype=float)
    u = np.random.default_rng(seed).random((n, len(p), 1))
    r = np.minimum((u > p.cumsum(axis=1)[None]).sum(axis=2), 2)
    return float(np.any([(r != np.array(c)).sum(axis=1) <= max_err for c in cols], axis=0).mean())


def robust_columns(p, q, pool, stakes, count: int = 3, min_p_win: float = 0.5) -> list[dict]:
    """Meilleures colonnes de chaque scénario, reclassées sur leur valeur prudente."""
    out = {}
    for est in (p, (p + q) / 2):
        for crowd in (CROWD, INDEPENDENT):
            for b in best_columns(est, q, pool, stakes, count, min_p_win, crowd):
                out[tuple(b["col"])] = assess(p, q, b["col"], pool, stakes)
    return sorted(out.values(), key=lambda v: -v["ev_prudent"])[:count]


# ----------------------------------------------------------------------------- site FDJ
def _state(path: str) -> dict:
    """Données structurées incluses dans la page (vide si la page n'en a pas)."""
    import requests
    r = requests.get(BASE + path, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    r.encoding = "utf-8"
    m = re.search(r'id="serverApp-state"[^>]*>(.*?)</script>', r.text, re.S)
    if not m:
        raise ValueError(f"page FDJ inattendue : {path}")
    s = m.group(1)
    for a, b in (("&q;", '"'), ("&s;", "'"), ("&l;", "<"), ("&g;", ">"), ("&a;", "&")):
        s = s.replace(a, b)
    return json.loads(s)


def open_grids() -> list[dict]:
    grids = _state("/grilles/ouvertes")["gridsResolver"]["grids"]
    return [g for g in grids if g["product"]["label"].startswith("Loto Foot") and g["product"]["numberEvents"] in SHARES]


def _collect_odds(x, out: dict) -> None:
    if isinstance(x, dict):
        for m in x.get("markets") or []:
            if (m.get("type") or {}).get("label") == "1/N/2" and len(m.get("outcomes", [])) == 3:
                o = {i["label"]: i["price"] for i in m["outcomes"]}
                if set(o) == set(SIGNS) and all(o.values()):
                    out.setdefault(x["id"], [float(o[s]) for s in SIGNS])
        for v in x.values():
            _collect_odds(v, out)
    elif isinstance(x, list):
        for v in x:
            _collect_odds(v, out)


def odds_for(ids: set, log=print) -> dict:
    """Cotes 1/N/2 par identifiant de match ; s'arrête dès que toutes sont trouvées."""
    first, out = _state("/paris-ouverts/football"), {}
    _collect_odds(first, out)
    foot = next(s for s in first["sportWithCompetitions"]["sports"] if s["slug"] == "football")
    for c in foot["competitions"]:
        if ids <= set(out):
            break
        if c["label"].startswith("Multi"):
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", c["label"].lower()).strip("-") or "x"
        try:
            _collect_odds(_state(f"/paris-ouverts/football/{slug}/{c['id']}"), out)
        except Exception as exc:
            log(f"[lotofoot] cotes {c['label']} indisponibles ({exc})")
        time.sleep(0.2)
    return {i: out[i] for i in ids if i in out}


# ----------------------------------------------------------------------------- historique des rapports
def _settled(game: int, draw: int) -> dict | None:
    g = _state(f"/grilles/loto-foot/loto-foot-{game}/{draw}").get("gridResolver")
    if not g or not g.get("winranks"):
        return None
    w = [r["rankNumberGrid"] for r in g["winranks"]]
    m = [r["rankAmount"] / 100 for r in g["winranks"]]
    # Mises : déduites des rangs inférieurs, dont le pourcentage est fixé par le règlement.
    est = [a * b / (PAYOUT * s) for a, b, s in zip(w[1:], m[1:], SHARES[game][1:]) if a > 0]
    return {"key": f"{game}-{draw}", "game": game, "draw": draw, "close": g["endValidationDate"],
            "jackpot": float(g["jackpot"]["amount"] or 0), "stakes": float(np.median(est)) if est else np.nan,
            "winners": w, "amounts": m, "results": [RESULT.get(e["result"], "?") for e in g["events"]]}


def update_history(grids: list[dict], log=print, depth: int = 45) -> pd.DataFrame:
    """Complète l'historique local ; FDJ ne garde en ligne qu'environ deux mois de rapports."""
    old = pd.read_parquet(HISTORY) if HISTORY.exists() else pd.DataFrame(columns=["key"])
    known, rows = set(old["key"]), []
    latest = {}
    for g in grids:
        k = g["product"]["numberEvents"]
        latest[k] = min(latest.get(k, 10 ** 9), g["internalDrawNumber"])
    for k in SHARES:                                   # aucune grille ouverte de ce type : on repart du dernier connu
        if k not in latest and len(old) and (old["game"] == k).any():
            latest[k] = int(old.loc[old["game"] == k, "draw"].max()) + 4
    for game, top in latest.items():
        empty = 0
        for draw in range(top - 1, top - 1 - depth, -1):
            if f"{game}-{draw}" in known:
                empty = 0
                if draw < top - 12:                    # au-delà, tout est déjà connu
                    break
                continue
            try:
                r = _settled(game, draw)
            except Exception as exc:
                log(f"[lotofoot] rapport {game}-{draw} illisible ({exc})")
                r = None
            time.sleep(0.15)
            if r:
                rows.append(r)
            empty = 0 if r else empty + 1
            if empty >= 8:
                break
    new = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        RAW.mkdir(parents=True, exist_ok=True)
        new.to_parquet(HISTORY, index=False)
    return new


def expected_stakes(hist: pd.DataFrame, game: int, jackpot: float) -> float:
    """Mises attendues : tirages passés au même jackpot garanti, sinon droite mises / jackpot."""
    d = hist[(hist["game"] == game)].dropna(subset=["stakes"])
    same = d[d["jackpot"] == jackpot]["stakes"]
    if len(same) >= 2 or d["jackpot"].nunique() < 2:
        return float((same if len(same) else d["stakes"]).median())
    b, a = np.polyfit(d["jackpot"], d["stakes"], 1)
    return float(max(a + b * jackpot, d["stakes"].min()))


# ----------------------------------------------------------------------------- suivi prospectif
def archive(rows: list[dict]) -> None:
    if not rows:
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if ARCHIVE.exists():
        df = pd.concat([pd.read_parquet(ARCHIVE), df], ignore_index=True)
    df.to_parquet(ARCHIVE, index=False)


def final_tickets(a: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par grille et par type de conseil : le dernier relevé AVANT la clôture."""
    a = a[pd.to_datetime(a["taken_at"], utc=True) < pd.to_datetime(a["close"], utc=True)]
    return a.sort_values("taken_at").drop_duplicates(["key", "kind"], keep="last").reset_index(drop=True)


def settle(col: str, results, amounts) -> float | None:
    """Gain d'une colonne à 1 € ; None si un match n'a pas de résultat normal (annulé, reporté)."""
    if "?" in list(results):
        return None
    err = sum(a != b for a, b in zip(col, results))
    return float(amounts[err]) if err < len(amounts) else 0.0


def scorecard(hist: pd.DataFrame) -> dict:
    out = {"needed": MIN_SETTLED}
    if not ARCHIVE.exists() or not len(hist):
        return out
    t = final_tickets(pd.read_parquet(ARCHIVE)).merge(hist[["key", "results", "amounts"]], on="key")
    if len(t):
        t["gain"] = [settle(c, r, m) for c, r, m in zip(t["col"], t["results"], t["amounts"])]
        for kind, g in t.dropna(subset=["gain"]).groupby("kind"):
            out[kind] = {"n": int(len(g)), "return": float(g["gain"].mean())}
    return out


# ----------------------------------------------------------------------------- analyse
def shares_settled(p: np.ndarray, q: np.ndarray) -> bool:
    """Faux tant que la répartition publiée repose sur trop peu de joueurs (ex. 99 % / 0 % / 0 % à l'ouverture)."""
    return bool(not ((q < 0.015) & (p > 0.05)).any() and np.abs(p - q).mean() < 0.12)


def analyse(g: dict, odds: dict, stakes: float, count: int = 3, min_p_win: float = 0.5) -> dict:
    game = g["product"]["numberEvents"]
    q = np.array([[{o["label"]: o["percentagePlayed"] for o in e["outcomes"]}.get(s, 0) for s in SIGNS]
                  for e in g["events"]], dtype=float)
    known = (q.sum(axis=1) > 0)
    q = np.where(known[:, None], np.maximum(q, 0.5), 1.0)
    q /= q.sum(axis=1, keepdims=True)
    priced = np.array([e["eventId"] in odds for e in g["events"]])
    p = np.array([fair(odds[e["eventId"]]) if ok else q[i] for i, (e, ok) in enumerate(zip(g["events"], priced))])
    jackpot = float(g["jackpot"]["amount"] or 0)
    pool = pools(game, stakes, jackpot)
    best = robust_columns(p, q, pool, stakes, count, min_p_win)
    reliable = bool(known.all() and priced.mean() >= 0.75 and shares_settled(p, q))
    return {"key": f"{game}-{g['internalDrawNumber']}", "game": game, "number": g["gridNumber"],
            "close": g["endValidationDate"], "jackpot": jackpot, "stakes": stakes, "priced": int(priced.sum()),
            "matches": [" – ".join(e["opponents"]) for e in g["events"]], "p": p.tolist(), "q": q.tolist(),
            "favourites": assess(p, q, p.argmax(axis=1), pool, stakes), "best": best, "reliable": reliable,
            "play": bool(reliable and best[0]["ev_prudent"] >= 1.05)}


def signs(col) -> str:
    return "".join(SIGNS[i] for i in col)


def _local(iso: str) -> str:
    return pd.Timestamp(iso).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")


def render(res: list[dict], score: dict) -> str:
    out = ["# Loto Foot — grilles ouvertes", "",
           "> Valeurs **théoriques**, pas encore confirmées par le suivi. La plupart des grilles perdent, même bien choisies.", ""]
    for a in res:
        out += [f"## Loto Foot {a['game']} n° {a['number']} — clôture {_local(a['close'])}", ""]
        if not a["reliable"]:
            out += ["**Inexploitable pour l'instant : cotes manquantes ou trop peu de joueurs. Aucun conseil.**", ""]
            continue
        out += [
                f"Mises attendues : {a['stakes']:,.0f} €".replace(",", " ")
                + (f" ; jackpot garanti : {a['jackpot']:,.0f} €".replace(",", " ") if a["jackpot"] else "")
                + f" ; cotes trouvées : {a['priced']}/{len(a['matches'])}.", "",
                "| Colonne | Valeur théorique par € | Valeur prudente | Sans le rang 1 | Chance de toucher un rang |", "|---|---|---|---|---|",
                f"| Favoris : {' '.join(signs(a['favourites']['col']))} | {a['favourites']['ev']:.2f} | {a['favourites']['ev_prudent']:.2f} | {a['favourites']['ev_no_first']:.2f} | {a['favourites']['p_win']:.1%} |"]
        out += [f"| Conseil : {' '.join(signs(b['col']))} | {b['ev']:.2f} | {b['ev_prudent']:.2f} | {b['ev_no_first']:.2f} | {b['p_win']:.1%} |" for b in a["best"]]
        out += ["", "| Match | Probabilité 1/N/2 | Joué par le public 1/N/2 |", "|---|---|---|"]
        out += [f"| {m} | {' / '.join(f'{x:.0%}' for x in p)} | {' / '.join(f'{x:.0%}' for x in q)} |"
                for m, p, q in zip(a["matches"], a["p"], a["q"])] + [""]
    out += ["## Suivi prospectif", ""]
    for kind in ("conseil", "favoris"):
        s = score.get(kind)
        out.append(f"- {kind} : " + (f"{s['n']} grilles notées, {s['return']:.2f} € rendus par € misé" if s else "aucune grille notée"))
    return "\n".join(out + [f"- Conclusion possible à partir de {score['needed']} grilles notées.", ""])


def run(log=print) -> dict:
    grids = open_grids()
    hist = update_history(grids, log)
    odds = odds_for({e["eventId"] for g in grids for e in g["events"]}, log)
    now = datetime.now(timezone.utc).isoformat()
    res = [analyse(g, odds, expected_stakes(hist, g["product"]["numberEvents"], float(g["jackpot"]["amount"] or 0)))
           for g in sorted(grids, key=lambda g: g["endValidationDate"])]
    archive([{"key": a["key"], "close": a["close"], "taken_at": now, "kind": kind, "col": signs(c["col"]), "ev": c["ev"],
              "data": json.dumps({"p": a["p"], "q": a["q"], "stakes": a["stakes"], "jackpot": a["jackpot"]})}
             for a in res if a["reliable"] for kind, c in (("conseil", a["best"][0]), ("favoris", a["favourites"]))])
    out = {"taken_at": now, "grids": res, "score": scorecard(hist)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "resume.json").write_text(json.dumps(out, ensure_ascii=False))
    (OUT_DIR / "rapport.md").write_text(render(res, out["score"]), encoding="utf-8")
    log(f"[lotofoot] {len(res)} grilles ouvertes, {len(hist)} rapports connus → {OUT_DIR / 'rapport.md'}")
    return out


if __name__ == "__main__":
    run()
    sys.exit(0)
