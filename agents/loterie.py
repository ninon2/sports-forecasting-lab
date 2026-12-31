"""Loteries FDJ : probabilités exactes, valeur réelle d'une grille, popularité des numéros, contrôle du hasard.

    python -m agents.loterie          # télécharge les archives officielles -> reports/loterie/rapport.md
    python -m agents.loterie --offline

AUCUN numéro n'est « prédit » : les tirages sont aléatoires (testé ici sur les archives). Seules deux choses
dépendent du joueur : QUAND jouer (jackpot redistribué, ventes) et choisir des numéros PEU JOUÉS (gains moins partagés).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import secrets
import sys
import zipfile
from math import comb, exp
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import ROOT

RAW = ROOT / "data" / "raw" / "fdj"
OUT_DIR = ROOT / "reports" / "loterie"
API = "https://www.sto.api.fdj.fr/anonymous/service-draw-info/v3/documentations/1a2b3c4d-9876-4562-b3fc-2c963f66"
ARCHIVES = {"loto": "afp6", "superloto": "afk6", "grandloto": "afg6", "euromillions": "afe6",
            "eurodreams": "afa5", "crescendo": "afa7"}
PAGES = {"loto": "loto", "euromillions": "euromillions-my-million"}

# n numéros parmi N, m « extra » parmi M ; ranks = (bons numéros, bons extra) du rang 1 au dernier.
_LOTO = {"n": 5, "N": 49, "m": 1, "M": 10, "col": "nombre_de_gagnant_au_rang{}", "rep": "rapport_du_rang{}",
         "main": "boule_{}", "extra": ["numero_chance"],
         "ranks": [[(5, 1)], [(5, 0)], [(4, 1)], [(4, 0)], [(3, 1)], [(3, 0)], [(2, 1)], [(2, 0)], [(1, 1), (0, 1)]]}
GAMES = {
    "loto": {**_LOTO, "label": "Loto", "price": 2.20},
    "superloto": {**_LOTO, "label": "Super Loto", "price": 3.0},
    "grandloto": {**_LOTO, "label": "Grand Loto", "price": 5.0},
    "euromillions": {"label": "EuroMillions", "price": 2.50, "n": 5, "N": 50, "m": 2, "M": 12, "main": "boule_{}",
                     "extra": ["etoile_1", "etoile_2"], "col": "nombre_de_gagnant_au_rang{}_Euro_Millions_en_europe",
                     "rep": "rapport_du_rang{}_Euro_Millions",
                     "ranks": [[r] for r in [(5, 2), (5, 1), (5, 0), (4, 2), (4, 1), (3, 2), (4, 0), (2, 2), (3, 1),
                                             (3, 0), (1, 2), (2, 1), (2, 0)]]},
    "eurodreams": {"label": "EuroDreams", "price": 2.50, "n": 6, "N": 40, "m": 1, "M": 5, "main": "boule_{}",
                   "extra": ["numero_dream"], "col": "nombre_de_gagnant_au_rang{}_Euro_Dreams_en_europe",
                   "rep": "rapport_du_rang{}_Euro_Dreams",
                   "ranks": [[(6, 1)], [(6, 0)], [(5, 0), (5, 1)], [(4, 0), (4, 1)], [(3, 0), (3, 1)], [(2, 0), (2, 1)]]},
    # La lettre (1 sur 6) est attribuée au hasard par FDJ : le joueur ne la choisit pas.
    "crescendo": {"label": "Crescendo", "price": 1.0, "n": 10, "N": 25, "m": 1, "M": 6, "main": "boule{}",
                  "extra": ["lettre"], "col": "nombre_de_gagnant_au_rang{}", "rep": "rapport_du_rang{}",
                  "ranks": [[(10, 0), (10, 1)], [(9, 1)], [(9, 0)], [(8, 1)], [(8, 0)], [(7, 1)], [(7, 0)], [(6, 1)],
                            [(6, 0)], [(k, 1) for k in range(6)]]},
}
# Crescendo : gains fixes des rangs 2 à 10 et part du jackpot versée à chacun à 19 h (règlement, art. 8.1.1 et 8.3.1).
CRES_FIXED = np.array([1000, 500, 100, 50, 14, 7, 2, 1, 1], dtype=float)
CRES_SHARE = np.array([.0096, .026, .04, .10, .0741, .246, .097, .2425, .1648])
MIN_EDGE = 0.05                     # marge exigée au-dessus du prix : les ventes ne sont pas connues à l'avance


# ----------------------------------------------------------------------------- probabilités (exactes)
def _hyper(k: int, n: int, N: int) -> float:
    return comb(n, k) * comb(N - n, n - k) / comb(N, n)


def rank_probs(game: str) -> np.ndarray:
    g = GAMES[game]
    return np.array([sum(_hyper(a, g["n"], g["N"]) * _hyper(b, g["m"], g["M"]) for a, b in r) for r in g["ranks"]])


def rank_of(game: str, main, extra, draw_main, draw_extra) -> int | None:
    hit = (len(set(main) & set(draw_main)), len(set(extra) & set(draw_extra)))
    return next((i for i, r in enumerate(GAMES[game]["ranks"], 1) if hit in r), None)


def share_factor(n_grids: float, p: float) -> float:
    """Part moyenne du jackpot touchée par un gagnant, partage avec les autres gagnants compris."""
    lam = n_grids * p
    return 1.0 if lam < 1e-12 else (1 - exp(-lam)) / lam


# ----------------------------------------------------------------------------- données officielles
def save_archive(csv: bytes, path: Path) -> None:
    if b";" not in csv[:500] or b"date_de_tirage" not in csv[:500]:
        raise ValueError(f"archive FDJ inattendue pour {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(csv)
    tmp.replace(path)


def update(log=print, only=None) -> list[str]:
    """Télécharge chaque archive ; en cas d'échec, la dernière copie locale est conservée. Renvoie les échecs."""
    import requests
    failed = []
    for game, code in ARCHIVES.items():
        if only and game not in only:
            continue
        try:
            r = requests.get(API + code, timeout=30)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            save_archive(z.read(next(n for n in z.namelist() if n.endswith(".csv"))), RAW / f"{game}.csv")
        except Exception as exc:
            failed.append(game)
            log(f"[loterie] {game} : téléchargement impossible ({exc}), copie locale conservée")
    return failed


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(r"\s", "", regex=True).str.replace(",", "."), errors="coerce")


def load(game: str) -> pd.DataFrame:
    """Un tirage par ligne, du plus ancien au plus récent : dt, main, extra, w1..wK (gagnants), r1..rK (gains), n."""
    g = GAMES[game]
    raw = (RAW / f"{game}.csv").read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    d = pd.read_csv(io.StringIO(text), sep=";", dtype=str, index_col=False)
    hour = d["heure_de_tirage"] if "heure_de_tirage" in d else "20:00:00"
    out = pd.DataFrame({"dt": pd.to_datetime(d["date_de_tirage"].str.strip() + " " + hour, dayfirst=True)})
    out["main"] = d[[g["main"].format(i) for i in range(1, g["n"] + 1)]].astype(int).values.tolist()
    out["extra"] = d[g["extra"]].apply(lambda c: c.str.strip()).values.tolist()
    if game != "crescendo":
        out["extra"] = out["extra"].map(lambda e: [int(x) for x in e])
    K = len(g["ranks"])
    for i in range(1, K + 1):
        out[f"w{i}"], out[f"r{i}"] = _num(d[g["col"].format(i)]), _num(d[g["rep"].format(i)])
    # Grilles vendues : tous gagnants / probabilité totale de gagner (des centaines de milliers de gagnants).
    out["n"] = out[[f"w{i}" for i in range(1, K + 1)]].sum(axis=1) / rank_probs(game).sum()
    if game == "euromillions":          # My Million : 1 code gagnant parmi les seules grilles françaises
        fr = sum(_num(d[g["col"].format(i).replace("europe", "france")]) for i in range(1, K + 1))
        out["n_fr"] = fr / rank_probs(game).sum()
    return out.sort_values("dt").reset_index(drop=True)


def announced_jackpot(game: str) -> float | None:
    """Jackpot annoncé sur fdj.fr pour le prochain tirage ; None si la page a changé (saisie manuelle alors)."""
    import html
    import requests
    try:
        s = requests.get(f"https://www.fdj.fr/jeux-de-tirage/{PAGES[game]}/comment-jouer", timeout=20,
                         headers={"User-Agent": "Mozilla/5.0"}).text
    except Exception:
        return None
    s = re.sub(r"<(script|style).*?</\1>", " ", s, flags=re.S)
    s = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)))
    # Bandeau du prochain tirage : « Vendredi 1 janvier 2027 2,50 € ... 25 millions € »
    m = re.search(r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi) \d+\w* \S+ 20\d\d.{0,120}?(\d+(?:,\d+)?) ?(?:millions|M€)",
                  s, flags=re.I)
    return float(m.group(1).replace(",", ".")) * 1e6 if m else None


# ----------------------------------------------------------------------------- valeur d'une grille
def grid_value(game: str, draws: pd.DataFrame, jackpot: float, recent: int = 104) -> dict:
    """Valeur moyenne (€) d'une grille simple pour un jackpot donné, d'après les gains récents réels."""
    p, K = rank_probs(game), len(GAMES[game]["ranks"])
    d = draws.tail(recent)
    low = float((d[[f"r{i}" for i in range(2, K + 1)]].to_numpy() * p[1:]).sum(axis=1).mean())
    if game in ("loto", "superloto", "grandloto"):      # les ventes montent avec le jackpot : tirages comparables
        near = d.assign(gap=(d["r1"] * d["w1"].clip(lower=1) - jackpot).abs()).nsmallest(15, "gap")
        n = float(near["n"].mean())
        codes = 10 * 20_000 / n if game == "loto" else 0.0
    else:
        n = float(d["n"].mean())
        codes = 1e6 / float(d["n_fr"].mean()) if game == "euromillions" else 0.0
    top = p[0] * jackpot * share_factor(n, p[0])
    if game == "eurodreams":                            # rentes : 20 000 €/mois x 30 ans ; 2 000 €/mois x 5 ans
        top = p[0] * 20_000 * 360
        low = float((d[["r3", "r4", "r5", "r6"]].to_numpy() * p[2:]).sum(axis=1).mean()) + p[1] * 2_000 * 60
    price = GAMES[game]["price"]
    ev = low + codes + top
    return {"ev": ev, "price": price, "return": ev / price, "ev_jackpot": top, "n_grids": n, "play": ev >= price * (1 + MIN_EDGE)}


def break_even(game: str, draws: pd.DataFrame) -> float | None:
    """Plus petit jackpot (M€ entier) pour lequel une grille vaut en moyenne son prix."""
    return next((j * 1e6 for j in range(1, 401) if grid_value(game, draws, j * 1e6)["ev"] >= GAMES[game]["price"]), None)


# ----------------------------------------------------------------------------- Crescendo de 19 h
def crescendo_jackpots(d: pd.DataFrame) -> pd.Series:
    """Jackpot mis en jeu à chaque tirage : +100 000 € par tirage sans gagnant, remis à 100 000 € après un gain."""
    out, j, day = [], 0, None
    for r in d.itertuples():
        if r.dt.date() != day:
            j, day = 0, r.dt.date()
        j += 100_000
        out.append(j)
        if r.w1 > 0:
            j = 0
    return pd.Series(out, index=d.index)


def crescendo_prizes(jackpot: float, n_grids: float) -> np.ndarray:
    """Gains moyens par rang à 19 h si personne n'a les 10 numéros ; le rang 1 vaut le jackpot."""
    p = rank_probs("crescendo")
    bonus = np.floor(CRES_SHARE * jackpot / (n_grids * p[1:]) * 10) / 10       # arrondi au dixième inférieur
    return np.concatenate([[jackpot], CRES_FIXED + bonus])


def crescendo_value(jackpot: float, n_grids: float) -> dict:
    p = rank_probs("crescendo")
    none = exp(-n_grids * p[0])                                                # personne d'autre n'a le jackpot
    fixed = float((CRES_FIXED * p[1:]).sum())
    shared = float((crescendo_prizes(jackpot, n_grids)[1:] * p[1:]).sum()) - fixed
    without = fixed + none * shared
    ev = without + p[0] * jackpot * share_factor(n_grids, p[0])
    return {"ev": ev, "ev_without_jackpot": without, "play": ev >= 1 + MIN_EDGE}


def crescendo_backtest(d: pd.DataFrame) -> pd.DataFrame:
    """Tirages de 19 h : décision prise avec les seules ventes des 8 samedis précédents, puis valeur constatée."""
    d = d.assign(jackpot=crescendo_jackpots(d))
    t = d[d["dt"].dt.hour == 19].copy()
    t["n_pred"] = t["n"].shift().rolling(8, min_periods=4).mean()
    t = t.dropna(subset=["n_pred"])
    t["ev_pred"] = [crescendo_value(j, n)["ev"] for j, n in zip(t["jackpot"], t["n_pred"])]
    t["play"] = t["ev_pred"] >= 1 + MIN_EDGE
    K = len(GAMES["crescendo"]["ranks"])
    paid = sum(t[f"w{i}"] * t[f"r{i}"] for i in range(1, K + 1))
    t["paid_per_grid"] = paid / t["n"]                                         # € réellement versés par € misé
    return t


def simulate_crescendo(jackpot: float, n_grids: float, grids: int, sims: int = 40_000, seed: int | None = None) -> dict:
    """Résultat net d'un samedi à 19 h avec `grids` grilles à 1 €. Si un AUTRE joueur a les 10 numéros
    (environ un samedi sur quatre), le jackpot n'est pas redistribué et il ne reste que les gains fixes."""
    p, rng = rank_probs("crescendo"), np.random.default_rng(seed)
    draws = rng.multinomial(grids, np.append(p, 1 - p.sum()), sims)[:, :-1]
    shared = rng.random(sims) < exp(-n_grids * p[0])
    fixed = np.concatenate([[jackpot / 2], CRES_FIXED])            # jackpot partagé avec l'autre gagnant
    net = np.where(shared, draws @ crescendo_prizes(jackpot, n_grids), draws @ fixed) - grids
    return {"p_loss": float((net < 0).mean()), "median": float(np.median(net)),
            "p10": float(np.quantile(net, .1)), "p90": float(np.quantile(net, .9))}


# ----------------------------------------------------------------------------- popularité et hasard
def fit_popularity(draws: np.ndarray, y: np.ndarray, N: int, ridge: float = 5.0) -> tuple[np.ndarray, float]:
    """Poids par numéro (> 0 = surjoué) et corrélation HORS échantillon (dernier quart des tirages)."""
    X = np.zeros((len(draws), N))
    np.put_along_axis(X, np.asarray(draws) - 1, 1, axis=1)

    def fit(a, b):
        a = a - a.mean(axis=0)
        return np.linalg.solve(a.T @ a + ridge * np.eye(N), a.T @ (b - b.mean()))
    cut = int(len(y) * 0.75)
    corr = float(np.corrcoef(X[cut:] @ fit(X[:cut], y[:cut]), y[cut:])[0, 1])
    return fit(X, y), corr


# Beaucoup de gagnants aux rangs élevés par rapport aux rangs faibles = numéros tirés très joués.
_RATIO = {"loto": ((5, 6), (7, 8)), "euromillions": ((9, 10), (12, 13)), "crescendo": ((6, 7), (8, 9)),
          "eurodreams": ((5,), (6,))}


def popularity(game: str, d: pd.DataFrame) -> tuple[np.ndarray, float]:
    a, b = _RATIO[game]
    y = np.log(sum(d[f"w{i}"] for i in a) / sum(d[f"w{i}"] for i in b)).to_numpy()
    return fit_popularity(np.array(d["main"].tolist()), y, GAMES[game]["N"])


def make_grids(game: str, count: int, weights: np.ndarray, seed: int | None = None, pool: int = 4000,
               extra_weights: np.ndarray | None = None) -> list[dict]:
    """Grilles au hasard, tirées parmi les 5 % de combinaisons les moins jouées. Mêmes chances de gagner que toute autre.
    `extra_weights` : étoiles tirées parmi la moitié la moins jouée."""
    g = GAMES[game]
    rng = np.random.default_rng(secrets.randbits(64) if seed is None else seed)
    cand = np.sort(np.argsort(rng.random((pool, g["N"])), axis=1)[:, :g["n"]] + 1, axis=1)
    runs = (np.diff(cand, axis=1) == 1).sum(axis=1)
    if game != "crescendo":                                  # suites de numéros : motif apprécié du public
        cand = cand[runs <= 1]
    cand = np.unique(cand, axis=0)
    best = cand[np.argsort(weights[cand - 1].sum(axis=1))[:max(count, len(cand) // 20)]]
    pick = best[rng.choice(len(best), count, replace=False)]
    few = np.arange(g["M"]) if extra_weights is None else np.argsort(extra_weights)[:g["M"] // 2]
    return [{"main": [int(x) for x in m],
             "extra": [] if game == "crescendo" else sorted(int(x) + 1 for x in rng.choice(few, g["m"], replace=False))}
            for m in pick]


def randomness(game: str, d: pd.DataFrame, window: int = 50) -> dict:
    return uniformity(np.array(d["main"].tolist()), GAMES[game]["N"], window)


def uniformity(M: np.ndarray, N: int, window: int = 50) -> dict:
    """Uniformité des tirages, et test des « numéros chauds » / « en retard » contre le hasard pur."""
    from scipy.stats import chi2
    g = {"n": M.shape[1], "N": N}
    X = np.zeros((len(M), g["N"]))
    np.put_along_axis(X, M - 1, 1, axis=1)
    f = X.sum(axis=0)
    stat = ((f - f.mean()) ** 2 / f.mean()).sum() * (g["N"] - 1) / (g["N"] - g["n"])
    hits = {"hot": [], "cold": []}
    for t in range(window, len(M)):
        order = np.argsort(X[t - window:t].sum(axis=0), kind="stable")
        hits["cold"].append(X[t, order[:g["n"]]].sum())
        hits["hot"].append(X[t, order[-g["n"]:]].sum())
    return {"n": len(M), "p_uniform": float(chi2.sf(stat, g["N"] - 1)), "expected": g["n"] ** 2 / g["N"],
            **{k: float(np.mean(v)) for k, v in hits.items()},
            "se": float(np.std(hits["hot"]) / np.sqrt(len(hits["hot"])))}


# ----------------------------------------------------------------------------- rapport
def next_loto_jackpot(d: pd.DataFrame) -> float:
    """Règlement 8.3.1 : 2 M€ après un gagnant, sinon +1 M€ (hors Super Loto et opérations spéciales)."""
    last = d.iloc[-1]
    return 2e6 if last["w1"] > 0 else float(last["r1"]) + 1e6


def summary(log=print) -> dict:
    out = {"games": {}, "pop": {}, "random": {}}
    for game in ("loto", "euromillions", "eurodreams"):
        d = load(game)
        jackpot = {"loto": lambda: next_loto_jackpot(d), "eurodreams": lambda: 0.0,
                   "euromillions": lambda: announced_jackpot("euromillions") or 17e6}[game]()
        out["games"][game] = {"last_draw": str(d["dt"].iloc[-1].date()), "jackpot": jackpot, **grid_value(game, d, jackpot),
                              "break_even": None if game == "eurodreams" else break_even(game, d)}
    c = load("crescendo")
    b = crescendo_backtest(c)
    n = float(c[c["dt"].dt.hour == 19]["n"].tail(8).mean())
    played = b[b["play"]]
    out["crescendo"] = {"last_draw": str(c["dt"].iloc[-1]), "n_pred": n,
                        "by_jackpot": {j: crescendo_value(j, n) for j in range(100_000, 700_001, 100_000)},
                        "backtest": {"n": len(b), "played": len(played), "paid": float(played["paid_per_grid"].mean()),
                                     "paid_no_jackpot_draws": float(played[played["w1"] == 0]["paid_per_grid"].mean()),
                                     "worst": float(played["paid_per_grid"].min()),
                                     "skipped_paid": float(b[~b["play"]]["paid_per_grid"].mean())}}
    gl = load("grandloto")
    p = rank_probs("grandloto")
    out["grandloto"] = [{"date": str(r.dt.date()), "paid": sum(getattr(r, f"w{i}") * getattr(r, f"r{i}")
                        for i in range(1, len(p) + 1)) / r.n, "won": bool(r.w1 > 0)} for r in gl.itertuples()]
    for game in _RATIO:
        d = c if game == "crescendo" else load(game)
        w, corr = popularity(game, d)
        out["pop"][game] = {"weights": w.tolist(), "corr": corr}
        out["random"][game] = randomness(game, d)
    return out


def euros(x: float, dec: int = 0) -> str:
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",") + " €"


def render(s: dict) -> str:
    c, bt = s["crescendo"], s["crescendo"]["backtest"]
    L_ = ["# Loteries — ce que vaut vraiment une grille", "",
          "> Les numéros ne se prédisent pas. Un avantage moyen n'empêche pas de perdre sa mise la plupart du temps.", "",
          "| Jeu | Dernier tirage connu | Jackpot retenu | Valeur moyenne d'une grille | Prix | Retour | Jackpot d'équilibre |",
          "|---|---|---|---|---|---|---|"]
    for k, g in s["games"].items():
        L_.append(f"| {GAMES[k]['label']} | {g['last_draw']} | {euros(g['jackpot']) if g['jackpot'] else 'rente'} | "
                  f"{euros(g['ev'], 2)} | {euros(g['price'], 2)} | {g['return']:.0%} | "
                  f"{euros(g['break_even']) if g['break_even'] else '—'} |")
    L_ += ["", "## Crescendo, tirage du samedi 19 h", "",
           "| Jackpot à 19 h | Valeur moyenne d'une grille à 1 € | Dont hors jackpot | Favorable |", "|---|---|---|---|"]
    L_ += [f"| {euros(j)} | {euros(v['ev'], 2)} | {euros(v['ev_without_jackpot'], 2)} | {'oui' if v['play'] else 'non'} |"
           for j, v in c["by_jackpot"].items()]
    L_ += ["", f"Vérification : {bt['played']} tirages sur {bt['n']} jugés favorables à l'avance ; FDJ y a versé en moyenne "
           f"{bt['paid']:.2f} € par € misé (minimum {bt['worst']:.2f}), contre {bt['skipped_paid']:.2f} € sur les autres.", "",
           "## Hasard : numéros « chauds » et « en retard »", "",
           "| Jeu | Tirages | p uniformité | Bons numéros au hasard | Chauds | En retard | Erreur type |", "|---|---|---|---|---|---|---|"]
    L_ += [f"| {GAMES[k]['label']} | {r['n']} | {r['p_uniform']:.2f} | {r['expected']:.3f} | {r['hot']:.3f} | {r['cold']:.3f} | "
           f"±{r['se']:.3f} |" for k, r in s["random"].items()]
    L_ += ["", "## Numéros les moins et les plus joués", "", "| Jeu | Moins joués | Plus joués | Fiabilité hors échantillon |",
           "|---|---|---|---|"]
    for k, r in s["pop"].items():
        o = np.argsort(r["weights"]) + 1
        L_.append(f"| {GAMES[k]['label']} | {', '.join(map(str, o[:8]))} | {', '.join(map(str, o[::-1][:8]))} | {r['corr']:.2f} |")
    return "\n".join(L_) + "\n"


def main(argv=None, log=print) -> int:
    ap = argparse.ArgumentParser(description="Loteries FDJ : valeur réelle des grilles")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    failed = [] if a.offline else update(log)
    s = summary(log)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "resume.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=lambda o: o.item()))
    (OUT_DIR / "rapport.md").write_text(render(s), encoding="utf-8")
    log(f"[loterie] → {OUT_DIR / 'rapport.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
