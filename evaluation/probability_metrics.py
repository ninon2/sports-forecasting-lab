"""Métriques probabilistes (implémentation autonome, sans dépendre du code des modèles)."""
from __future__ import annotations

import numpy as np
import pandas as pd

OUT = ("H", "D", "A")


def prob_matrix(df: pd.DataFrame, model: str) -> np.ndarray:
    return df[[f"p_{model}_{o}" for o in OUT]].to_numpy(dtype=float)


def row_logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))


def row_brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    onehot = np.eye(p.shape[1])[y]
    return ((p - onehot) ** 2).sum(axis=1)


def row_rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked Probability Score (outcomes ordonnés H < D < A), standard en football."""
    onehot = np.eye(p.shape[1])[y]
    cp, co = np.cumsum(p, axis=1)[:, :-1], np.cumsum(onehot, axis=1)[:, :-1]
    return ((cp - co) ** 2).sum(axis=1) / (p.shape[1] - 1)


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for k, o in enumerate(OUT):
        b = np.clip(np.digitize(p[:, k], edges) - 1, 0, bins - 1)
        for i in range(bins):
            m = b == i
            if m.sum() == 0:
                continue
            obs = float((y[m] == k).mean())
            n = int(m.sum())
            se = np.sqrt(max(obs * (1 - obs), 1e-9) / n)
            rows.append({"outcome": o, "bin_low": edges[i], "bin_high": edges[i + 1], "n": n,
                         "mean_pred": float(p[m, k].mean()), "observed": obs,
                         "ci_low": max(0.0, obs - 1.96 * se), "ci_high": min(1.0, obs + 1.96 * se)})
    return pd.DataFrame(rows)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(p, y, bins)
    if t.empty:
        return float("nan")
    # Moyenne des ECE par issue (t["n"].sum() = 3 x nombre de matchs).
    return float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum())


def summarize(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    return {
        "n": int(len(y)),
        "log_loss": float(row_logloss(p, y).mean()),
        "brier": float(row_brier(p, y).mean()),
        "rps": float(row_rps(p, y).mean()),
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "ece": expected_calibration_error(p, y, bins),
        "mean_p_draw": float(p[:, 1].mean()),
        "obs_draw_rate": float((y == 1).mean()),
    }


def binary_summary(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {"n": int(len(y)), "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2))}
