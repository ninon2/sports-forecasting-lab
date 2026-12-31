"""Keno FDJ (16 numéros tirés parmi 56) : retour exact de chaque façon de jouer, d'après le tableau de lots officiel.

    python -m agents.keno [--offline]        # -> reports/keno/rapport.md

Les gains sont FIXES : aucun numéro ne vaut mieux qu'un autre, ni en probabilité ni en gain. Seuls le nombre de numéros
cochés et l'option Multiplicateur changent ce que l'on perd en moyenne.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from datetime import date
from functools import lru_cache
from math import comb

import numpy as np
import pandas as pd

from agents import loterie as L
from core.config import ROOT

N, DRAWN = 56, 16
RULE_DATE = date(2026, 3, 30)                # règlement dont viennent TABLE (art. 8.1) et MULT (art. 2.2)
RULES_PAGE = "https://www.fdj.fr/infos/reglements"
ARCHIVE = "bft6"                             # tirages depuis novembre 2025 (formule à 56 numéros)
CSV = L.RAW / "keno.csv"
OUT_DIR = ROOT / "reports" / "keno"
TABLE = {10: {10: 200_000, 9: 2000, 8: 150, 7: 15, 6: 5, 5: 2, 0: 2}, 9: {9: 30_000, 8: 100, 7: 25, 6: 8, 5: 2, 4: 1, 0: 2},
         8: {8: 8000, 7: 100, 6: 30, 5: 5, 0: 2}, 7: {7: 3000, 6: 90, 5: 5, 4: 2}, 6: {6: 900, 5: 30, 4: 3},
         5: {5: 80, 4: 10, 3: 2}, 4: {4: 70, 3: 3}}              # cochés -> {trouvés: gain pour 1 €}
MULT = {2: 0.67, 3: 0.27, 5: 0.06}           # 1 chance sur 1,49 / 3,70 / 16,67 ; l'option double la mise


def prob(n: int, k: int) -> float:
    return comb(n, k) * comb(N - n, DRAWN - k) / comb(N, DRAWN)


def value(n: int, multiplier: bool = False) -> dict:
    """Pour 1 € de mise de base. `return` : part des mises rendue en moyenne."""
    coef, cost = (sum(m * p for m, p in MULT.items()), 2) if multiplier else (1.0, 1)
    t = TABLE[n]
    best = 1.0 if not multiplier else 2.0
    ways = [(m, p) for m, p in MULT.items()] if multiplier else [(1, 1.0)]
    return {"cost": cost, "return": coef * sum(prob(n, k) * v for k, v in t.items()) / cost,
            "return_without_top": coef * sum(prob(n, k) * v for k, v in t.items() if k != n) / cost,
            "p_any": sum(prob(n, k) for k in t), "top": t[n], "one_in_top": 1 / prob(n, n),
            "p_profit": sum(prob(n, k) * p for k, v in t.items() for m, p in ways if m * v > best)}


def payout(picked, drawn, stake: float = 1, coef: int = 1) -> float:
    return float(TABLE[len(picked)].get(len(set(picked) & set(drawn)), 0) * stake * coef)


def simulate(n: int, draws: int, stake: float = 1, multiplier: bool = False, sims: int = 40_000, seed: int | None = None) -> dict:
    """Résultat net après `draws` tirages, une grille par tirage."""
    rng = np.random.default_rng(seed)
    cells = [(prob(n, k) * p, v * m) for k, v in TABLE[n].items() for m, p in (MULT.items() if multiplier else [(1, 1.0)])]
    p, gain = np.array([c[0] for c in cells]), np.array([c[1] for c in cells])
    cost = draws * stake * (2 if multiplier else 1)
    net = rng.multinomial(draws, np.append(p, 1 - p.sum()), sims)[:, :-1] @ gain * stake - cost
    return {"cost": cost, "p_loss": float((net < 0).mean()), "mean": float(net.mean()), "median": float(np.median(net)),
            "p10": float(np.quantile(net, .1)), "p90": float(np.quantile(net, .9))}


def backtest(draws: np.ndarray, n: int, grids: int = 5_000, seed: int = 0) -> float:
    """Part des mises rendue par des grilles au hasard sur de vrais tirages (gros lot compris)."""
    rng = np.random.default_rng(seed)
    picks = np.argsort(rng.random((grids, N)), axis=1)[:, :n]
    X = np.zeros((len(draws), N), dtype=np.float32)
    np.put_along_axis(X, np.asarray(draws) - 1, 1, axis=1)
    G = np.zeros((grids, N), dtype=np.float32)
    np.put_along_axis(G, picks, 1, axis=1)
    pay = np.array([TABLE[n].get(k, 0) for k in range(n + 1)], dtype=float)
    return float(pay[(G @ X.T).round().astype(int)].mean())


# ----------------------------------------------------------------------------- données
@lru_cache(maxsize=1)
def rules_page() -> str:
    import requests
    r = requests.get(RULES_PAGE, timeout=40, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.text.replace('\\"', '"')


def rule_is_current(html: str, name: str, used: date) -> bool | None:
    """Faux si FDJ a publié un règlement plus récent que celui recopié ici ; None si la page est illisible."""
    ds = [date(int(y), int(m), int(d)) for d, m, y in re.findall(
        rf'"title":"\s*Règlement {name}\s*","subTitle":"À partir du (\d\d)/(\d\d)/(\d{{4}})', html, flags=re.I)]
    return max(ds) <= used if ds else None


def update() -> None:
    import requests
    r = requests.get(L.API + ARCHIVE, timeout=30)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    L.save_archive(z.read(next(n for n in z.namelist() if n.endswith(".csv"))), CSV)


def load() -> pd.DataFrame:
    d = pd.read_csv(CSV, sep=";", dtype=str, index_col=False, encoding="utf-8-sig")
    out = pd.DataFrame({"dt": pd.to_datetime(d["date_de_tirage"].str.strip(), dayfirst=True)})
    out["main"] = d[[f"boule{i}" for i in range(1, DRAWN + 1)]].astype(int).values.tolist()
    out["coef"] = pd.to_numeric(d["multiplicateur"])
    return out.sort_values("dt").reset_index(drop=True)


# ----------------------------------------------------------------------------- rapport
def summary(rule_ok: bool | None) -> dict:
    d = load()
    M = np.array(d["main"].tolist())
    return {"last_draw": str(d["dt"].iloc[-1].date()), "draws": len(d), "rule_ok": rule_ok,
            "random": L.uniformity(M, N), "backtest": {n: backtest(M, n) for n in TABLE},
            "coef": {int(k): int(v) for k, v in d["coef"].value_counts().sort_index().items()}}


def render(s: dict) -> str:
    out = ["# Keno — ce que rend chaque façon de jouer", "",
           "> Toutes les formules perdent en moyenne. Aucun numéro n'est meilleur qu'un autre.", ""]
    if s["rule_ok"] is not True:
        out += ["**Attention : règlement FDJ modifié ou non vérifié, tableau de gains peut-être périmé.**", ""]
    out += ["| Numéros cochés | Retour | Retour avec Multiplicateur | Gagner quelque chose | Gros lot pour 1 € | 1 chance sur |",
            "|---|---|---|---|---|---|"]
    for n in sorted(TABLE):
        a, b = value(n), value(n, True)
        out.append(f"| {n} | {a['return']:.1%} | {b['return']:.1%} | {a['p_any']:.1%} | {L.euros(a['top'])} | "
                   f"{a['one_in_top']:,.0f} |".replace(",", " "))
    r = s["random"]
    out += ["", f"Hasard, sur {r['n']} tirages : p d'uniformité {r['p_uniform']:.2f} ; 16 numéros au hasard en trouvent "
            f"{r['expected']:.2f}, les « chauds » {r['hot']:.2f}, les « en retard » {r['cold']:.2f} (±{r['se']:.2f})."]
    return "\n".join(out) + "\n"


def main(argv=None, log=print) -> int:
    ap = argparse.ArgumentParser(description="Keno FDJ : retour exact des formules")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    failed, ok = False, None
    if not a.offline:
        try:
            update()
        except Exception as exc:
            failed = True
            log(f"[keno] téléchargement impossible ({exc}), copie locale conservée")
        try:
            ok = rule_is_current(rules_page(), "Keno", RULE_DATE)
        except Exception as exc:
            log(f"[keno] règlement non vérifié ({exc})")
        if ok is not True:
            log("[keno] ATTENTION : règlement modifié ou illisible, tableau de gains à contrôler")
    s = summary(ok)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "resume.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=lambda o: o.item()))
    (OUT_DIR / "rapport.md").write_text(render(s), encoding="utf-8")
    log(f"[keno] {s['draws']} tirages → {OUT_DIR / 'rapport.md'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
