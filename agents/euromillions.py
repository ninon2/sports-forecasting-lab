"""EuroMillions – My Million : valeur d'une grille, option Étoile+, numéros et étoiles délaissés (testés hors échantillon).

    python -m agents.euromillions [--offline]        # -> reports/euromillions/rapport.md
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date
from math import comb

import numpy as np
import pandas as pd

from agents import loterie as L
from core.config import ROOT

G = L.GAMES["euromillions"]
OUT_DIR = ROOT / "reports" / "euromillions"
RULE_DATE = date(2025, 3, 31)
STAR_PRICE = 1.0
STAR_RANKS = [(5, 1), (4, 2), (4, 1), (3, 2), (2, 2), (3, 1), (1, 2), (0, 2), (2, 1), (0, 1)]    # règlement, art. 6.1.3


def joint_probs() -> np.ndarray:
    """P(a bons numéros, b bonnes étoiles), tableau 6 x 3."""
    return np.array([[L._hyper(a, 5, 50) * L._hyper(b, 2, 12) for b in range(3)] for a in range(6)])


def etoile_probs() -> np.ndarray:
    J = joint_probs()
    return np.array([J[r] for r in STAR_RANKS])


def multiple_cost(numbers: int, stars: int, option: bool = False) -> float:
    return comb(numbers, 5) * comb(stars, 2) * (G["price"] + (STAR_PRICE if option else 0))


def load_star() -> pd.DataFrame:
    """Gains unitaires Étoile+ par rang (r1..r10), du plus ancien au plus récent."""
    raw = (L.RAW / "euromillions.csv").read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    d = pd.read_csv(io.StringIO(text), sep=";", dtype=str, index_col=False)
    out = pd.DataFrame({f"r{i}": L._num(d[f"rapport_du_rang{i}_Etoile+"]) for i in range(1, 11)})
    out["dt"] = pd.to_datetime(d["date_de_tirage"].str.strip(), dayfirst=True)
    return out.sort_values("dt").reset_index(drop=True)


def recent_prizes(d: pd.DataFrame, ranks: int, recent: int = 104) -> np.ndarray:
    """Gain moyen par rang quand il y a eu un gagnant."""
    x = d[[f"r{i}" for i in range(1, ranks + 1)]].tail(recent)
    return x.where(x > 0).mean().fillna(0).to_numpy()


def etoile_value(star: pd.DataFrame, recent: int = 104) -> float:
    """Valeur moyenne de l'option à 1 €."""
    x = star[[f"r{i}" for i in range(1, 11)]].tail(recent).fillna(0).to_numpy()
    return float((x * etoile_probs()).sum(axis=1).mean())


def simulate(grids: int, main_prizes, star_prizes, option: bool, sims: int = 40_000, seed: int | None = None) -> dict:
    """Résultat net d'un tirage avec `grids` grilles simples différentes (My Million non compté)."""
    pay = np.zeros((6, 3))
    for i, r in enumerate(G["ranks"]):
        pay[r[0]] += main_prizes[i]
    if option:
        for i, r in enumerate(STAR_RANKS):
            pay[r] += star_prizes[i]
    cost = grids * (G["price"] + (STAR_PRICE if option else 0))
    won = np.random.default_rng(seed).multinomial(grids, joint_probs().ravel(), sims) @ pay.ravel()
    return {"cost": cost, "p_nothing": float((won == 0).mean()), "p_loss": float((won < cost).mean()),
            "median": float(np.median(won - cost))}


def star_popularity(d: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Étoiles surjouées : gagnants 2 numéros + 2 étoiles rapportés aux gagnants 2 numéros sans étoile."""
    return L.fit_popularity(np.array(d["extra"].tolist()), np.log(d["w8"] / d["w13"]).to_numpy(), G["M"])


def backtest_unpopular(d: pd.DataFrame, grids: int = 6_000, seed: int = 0) -> dict:
    """Popularité apprise sur les 75 % premiers tirages ; gains réels (rangs 4 à 13) sur les suivants, grilles
    délaissées contre grilles au hasard. Les rangs 1 à 3, trop rares, sont exclus."""
    cut, rng = int(len(d) * .75), np.random.default_rng(seed)
    old, new = d.iloc[:cut], d.iloc[cut:]
    w, sw = L.popularity("euromillions", old)[0], star_popularity(old)[0]
    X, S = np.zeros((len(new), 50), np.float32), np.zeros((len(new), 12), np.float32)
    np.put_along_axis(X, np.array(new["main"].tolist()) - 1, 1, axis=1)
    np.put_along_axis(S, np.array(new["extra"].tolist()) - 1, 1, axis=1)
    rank = np.full((6, 3), -1)
    for i, r in enumerate(G["ranks"]):
        rank[r[0]] = i
    pay = np.column_stack([new[f"r{i}"].fillna(0).to_numpy(float) if i > 3 else np.zeros(len(new)) for i in range(1, 14)]
                          + [np.zeros(len(new))])                       # dernière colonne : perdu (indice -1)

    def paid(picks):
        A, B = np.zeros((len(picks), 50), np.float32), np.zeros((len(picks), 12), np.float32)
        for i, g in enumerate(picks):
            A[i, np.array(g["main"]) - 1] = 1
            B[i, np.array(g["extra"]) - 1] = 1
        k = rank[(A @ X.T).round().astype(int), (B @ S.T).round().astype(int)]
        return pay[np.arange(len(new))[None, :], k].mean(axis=0)
    uniform = [{"main": rng.choice(50, 5, replace=False) + 1, "extra": rng.choice(12, 2, replace=False) + 1} for _ in range(grids)]
    a, b = paid(L.make_grids("euromillions", grids, w, seed=seed, pool=200_000, extra_weights=sw)), paid(uniform)
    return {"draws": len(new), "unpopular": float(a.mean()), "random": float(b.mean()),
            "gain": float((a - b).mean()), "se": float((a - b).std() / np.sqrt(len(new)))}


def summary(rule_ok: bool | None, jackpot: float | None) -> dict:
    d, star = L.load("euromillions"), load_star()
    w, corr = L.popularity("euromillions", d)
    sw, scorr = star_popularity(d)
    return {"last_draw": str(d["dt"].iloc[-1].date()), "rule_ok": rule_ok, "announced": jackpot is not None,
            "jackpot": jackpot or 17e6, "value": L.grid_value("euromillions", d, jackpot or 17e6),
            "break_even": L.break_even("euromillions", d), "option": etoile_value(star),
            "prizes": recent_prizes(d, 13).tolist(), "star_prizes": recent_prizes(star, 10).tolist(),
            "weights": w.tolist(), "corr": corr, "star_weights": sw.tolist(), "star_corr": scorr,
            "random": L.randomness("euromillions", d), "backtest": backtest_unpopular(d)}


def render(s: dict) -> str:
    v, b = s["value"], s["backtest"]
    o, so = np.argsort(s["weights"]) + 1, np.argsort(s["star_weights"]) + 1
    warn = [] if s["rule_ok"] is True else ["**Attention : règlement FDJ modifié ou non vérifié.**", ""]
    return "\n".join([
        "# EuroMillions – My Million", "", "> Aucun numéro n'est prédit. Une grille perd en moyenne, quel que soit le jackpot.", "", *warn,
        f"- Jackpot {'annoncé' if s['announced'] else 'minimum (annonce non lue)'} : {L.euros(s['jackpot'])}",
        f"- Une grille à 2,50 € vaut en moyenne {L.euros(v['ev'], 2)} ({v['return']:.0%})",
        f"- L'option Étoile+ à 1 € vaut en moyenne {L.euros(s['option'], 2)}",
        f"- Jackpot d'équilibre : {L.euros(s['break_even']) if s['break_even'] else 'jamais atteint'} (plafond du jeu : 250 M€)",
        f"- Numéros les moins joués : {', '.join(map(str, o[:10]))} ; étoiles : {', '.join(map(str, so[:4]))}",
        f"- Test sur {b['draws']} tirages non utilisés pour l'apprentissage, rangs 4 à 13 : {b['unpopular']:.3f} € par grille délaissée, "
        f"{b['random']:.3f} € au hasard (écart {b['gain']:+.3f} ± {b['se']:.3f})", ""])


def main(argv=None, log=print) -> int:
    from agents.keno import rule_is_current, rules_page
    ap = argparse.ArgumentParser(description="EuroMillions : valeur réelle d'une grille")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    failed, ok, jackpot = [], None, None
    if not a.offline:
        failed = L.update(log, only=("euromillions",))
        jackpot = L.announced_jackpot("euromillions")
        try:
            ok = rule_is_current(rules_page(), "Euromillions", RULE_DATE)
        except Exception as exc:
            log(f"[euromillions] règlement non vérifié ({exc})")
        if ok is not True:
            log("[euromillions] ATTENTION : règlement modifié ou illisible, règles à contrôler")
    s = summary(ok, jackpot)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "resume.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=lambda o: o.item()))
    (OUT_DIR / "rapport.md").write_text(render(s), encoding="utf-8")
    log(f"[euromillions] → {OUT_DIR / 'rapport.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
