"""Pronostics lisibles : matchs à venir classés par probabilité, avec la réussite RÉELLE observée.

    python -m agents.picks        # reports/live/pronostics.md à partir de la dernière prévision `live`

Une probabilité élevée n'est pas un pari gagnant : la cote baisse d'autant. Chaque ligne affiche donc
aussi le rendement historique de sa tranche de confiance. Aucune mise n'est placée.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from core.config import ROOT

LIVE_DIR = ROOT / "reports" / "live"
RUNS = ROOT / "reports" / "runs"
BANDS = (0.0, 0.5, 0.6, 0.7, 0.8)
SIGN = ("1", "N", "2")
DOUBLE = ("X2", "12", "1X")          # indexé par l'issue la MOINS probable


def _probs(df: pd.DataFrame) -> np.ndarray:
    return df[[f"p_blend_market_{o}" for o in "HDA"]].to_numpy(dtype=float)


def confidence_table(history: pd.DataFrame) -> pd.DataFrame:
    """Réussite et rendement (cote moyenne, mise fixe) du favori, par tranche de probabilité."""
    h = history.dropna(subset=[f"p_blend_market_{o}" for o in "HDA"] + [f"odds_pre_avg_{o}" for o in "HDA"] + ["result"])
    p, n = _probs(h), np.arange(len(h))
    i = p.argmax(axis=1)
    hit = i == h["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    odds = h[[f"odds_pre_avg_{o}" for o in "HDA"]].to_numpy(dtype=float)[n, i]
    pnl = np.where(hit, odds - 1, -1.0)
    rows = []
    for low, high in zip(BANDS, BANDS[1:] + (1.01,)):
        m = (p[n, i] >= low) & (p[n, i] < high)
        rows.append({"low": low, "high": min(high, 1.0), "n": int(m.sum()),
                     "hit_rate": float(hit[m].mean()) if m.any() else np.nan,
                     "roi": float(pnl[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def rank_picks(pred: pd.DataFrame, table: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Matchs pas encore commencés, du favori le plus probable au moins probable."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    d = pred[pred["kickoff_utc"] > now].dropna(subset=[f"p_blend_market_{o}" for o in "HDA"]).reset_index(drop=True)
    p, n = _probs(d), np.arange(len(d))
    i, j = p.argmax(axis=1), p.argmin(axis=1)
    band = np.searchsorted(table["low"].to_numpy(), p[n, i], side="right") - 1
    out = d[["kickoff_utc", "league", "home_team", "away_team"]].copy()
    out["pick"] = np.array(SIGN)[i]
    out["p_pick"] = p[n, i]
    out["odds"] = d[[f"odds_pre_avg_{o}" for o in "HDA"]].to_numpy(dtype=float)[n, i]
    out["hist_hit_rate"] = table["hit_rate"].to_numpy()[band]
    out["hist_roi"] = table["roi"].to_numpy()[band]
    out["double_chance"] = np.array(DOUBLE)[j]
    out["p_double"] = 1 - p[n, j]
    return out.sort_values("p_pick", ascending=False, kind="stable").reset_index(drop=True)


def _pct(x: float, signed: bool = False) -> str:
    return "n/d" if pd.isna(x) else f"{x:+.1%}" if signed else f"{x:.0%}"


def render(picks: pd.DataFrame, table: pd.DataFrame) -> str:
    lines = ["# Pronostics — matchs à venir", "",
             "> **Aucun avantage sur le marché n'a été démontré** : sur l'historique, jouer ces favoris à la cote "
             "moyenne ne rapporte rien de démontré et perd dans la plupart des tranches, même quand la réussite "
             "est élevée. Un petit rendement positif sur une seule tranche relève du hasard. Aucune mise réelle.", ""]
    if picks.empty:
        lines.append("Aucun match à venir dans la dernière prévision (relancer `python -m agents.live predict`).")
    else:
        lines += ["1 = domicile, N = nul, 2 = extérieur. Cotes relevées au moment de la prévision.", "",
                  "| Coup d'envoi (UTC) | Match | Pronostic | Probabilité | Cote | Réussite observée | Rendement observé "
                  "| Double chance |", "|---|---|---|---|---|---|---|---|"]
        for r in picks.itertuples():
            odds = "n/d" if pd.isna(r.odds) else f"{r.odds:.2f}"
            lines.append(f"| {r.kickoff_utc:%d/%m %H:%M} | {r.league} {r.home_team} – {r.away_team} | {r.pick} | "
                         f"{_pct(r.p_pick)} | {odds} | {_pct(r.hist_hit_rate)} | {_pct(r.hist_roi, True)} | "
                         f"{r.double_chance} ({_pct(r.p_double)}) |")
    lines += ["", "## Ce que valent ces probabilités (historique hors échantillon)", "",
              "| Probabilité du favori | Matchs | Réussite | Rendement |", "|---|---|---|---|"]
    lines += [f"| {t.low:.0%} à {t.high:.0%} | {t.n} | {_pct(t.hit_rate)} | {_pct(t.roi, True)} |"
              for t in table.itertuples()]
    return "\n".join(lines) + "\n"


def reference_history() -> pd.DataFrame:
    runs = sorted(RUNS.glob("*_reference_v2/predictions.parquet"))
    if not runs:
        raise SystemExit("Historique absent : lancer `python -m agents.orchestrator --config configs/reference_v2.yaml`.")
    return pd.read_parquet(runs[-1])


def latest_live() -> pd.DataFrame | None:
    runs = sorted(LIVE_DIR.glob("*_live/predictions.parquet"))
    return pd.read_parquet(runs[-1]) if runs else None


def main(log=print) -> int:
    pred = latest_live()
    if pred is None:
        log("[pronostics] aucune prévision : lancer `python -m agents.live predict`")
        return 1
    table = confidence_table(reference_history())
    path = LIVE_DIR / "pronostics.md"
    path.write_text(render(rank_picks(pred, table), table), encoding="utf-8")
    log(f"[pronostics] → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
