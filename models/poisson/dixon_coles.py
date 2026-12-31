"""Modèle de buts Dixon-Coles (1997) avec pondération temporelle et régularisation ridge.

Ajusté séparément par championnat. Produit la distribution complète des scores, d'où
découlent H/D/A et des marchés dérivés (plus/moins de 2,5 buts, les deux équipes marquent).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from models.base import ProbModel, normalize


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return np.clip(t, 1e-10, None)


class LeagueDixonColes:
    def __init__(self, xi: float, window_days: int, ridge: float, max_goals: int):
        self.xi, self.window_days, self.ridge, self.max_goals = xi, window_days, ridge, max_goals
        self.params_: np.ndarray | None = None

    def fit(self, g: pd.DataFrame, ref_time: pd.Timestamp, warm: np.ndarray | None = None):
        age = (ref_time - g["kickoff_utc"]).dt.total_seconds().to_numpy() / 86400
        keep = age <= self.window_days
        g, age = g[keep], age[keep]
        self.teams_ = sorted(set(g["home_team"]) | set(g["away_team"]))
        idx = {t: i for i, t in enumerate(self.teams_)}
        n = len(self.teams_)
        hi = g["home_team"].map(idx).to_numpy()
        ai = g["away_team"].map(idx).to_numpy()
        x = g["home_goals"].to_numpy(dtype=float)
        y = g["away_goals"].to_numpy(dtype=float)
        w = np.exp(-self.xi * age)
        const = gammaln(x + 1) + gammaln(y + 1)

        def nll(p):
            att, dfn, home, rho = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
            lam = np.exp(att[hi] + dfn[ai] + home)
            mu = np.exp(att[ai] + dfn[hi])
            ll = (np.log(_tau(x, y, lam, mu, rho)) + x * np.log(lam) - lam + y * np.log(mu) - mu - const)
            return -(w * ll).sum() / w.sum() + self.ridge * (att @ att + dfn @ dfn) / n

        p0 = np.zeros(2 * n + 2)
        p0[2 * n] = 0.25
        if warm is not None and getattr(self, "_warm_teams", None) is not None:
            prev = {t: i for i, t in enumerate(self._warm_teams)}
            m = len(self._warm_teams)
            for t, i in idx.items():
                if t in prev:
                    p0[i], p0[n + i] = warm[prev[t]], warm[m + prev[t]]
            p0[2 * n:] = warm[2 * m:]
        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.3, 0.3)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
        self.params_ = res.x
        self._warm_teams = list(self.teams_)
        att, dfn = res.x[:n], res.x[n:2 * n]
        # Prior pour une équipe inconnue (souvent promue) : attaque faible, défense faible.
        self.unknown_att_ = float(np.quantile(att, 0.25))
        self.unknown_def_ = float(np.quantile(dfn, 0.75))
        self.converged_ = bool(res.success)
        return self

    def _team(self, team: str) -> tuple[float, float]:
        n = len(self.teams_)
        try:
            i = self.teams_.index(team)
            return self.params_[i], self.params_[n + i]
        except ValueError:
            return self.unknown_att_, self.unknown_def_

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        n = len(self.teams_)
        ah, dh = self._team(home)
        aa, da = self._team(away)
        lam = np.exp(ah + da + self.params_[2 * n])
        mu = np.exp(aa + dh)
        g = np.arange(self.max_goals + 1)
        from scipy.stats import poisson
        m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        xx, yy = np.meshgrid(g, g, indexing="ij")
        m = m * _tau(xx, yy, np.full_like(m, lam), np.full_like(m, mu), self.params_[2 * n + 1])
        return m / m.sum()


def outcome_probs(m: np.ndarray) -> np.ndarray:
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


def derived_markets(m: np.ndarray) -> dict:
    """Marchés dérivés ET probabilités jointes intra-match, tirés de la même matrice des scores :
    deux sélections d'un même match ne sont pas indépendantes (ex. victoire domicile et +2,5 buts)."""
    g = np.arange(m.shape[0])
    total = g[:, None] + g[None, :]
    over = total > 2.5
    home, draw, away = np.tril(np.ones_like(m), -1) > 0, np.eye(len(g)) > 0, np.triu(np.ones_like(m), 1) > 0
    flat = np.argsort(m, axis=None)[::-1][:3]
    top = [f"{i}-{j}:{m[i, j]:.3f}" for i, j in zip(*np.unravel_index(flat, m.shape))]
    keep = np.argwhere(m >= 0.005)
    dist = ";".join(f"{i}-{j}:{m[i, j]:.4f}" for i, j in keep)     # distribution complète (p >= 0,5 %)
    return {"p_over25": float(m[over].sum()),
            "p_btts": float(m[1:, 1:].sum()),
            "p_H_over25": float(m[home & over].sum()), "p_D_over25": float(m[draw & over].sum()),
            "p_A_over25": float(m[away & over].sum()),
            "p_H_btts": float(m[1:, 1:][np.tril(np.ones((len(g) - 1, len(g) - 1)), -1) > 0].sum()),
            "top_scores": " ".join(top), "score_distribution": dist}


class DixonColesModel(ProbModel):
    name = "dixon_coles"

    def __init__(self, xi_per_day=0.0019, window_days=1100, ridge=0.05, max_goals=10):
        self.kw = dict(xi=xi_per_day, window_days=window_days, ridge=ridge, max_goals=max_goals)
        self.leagues_: dict[str, LeagueDixonColes] = {}

    def fit(self, train: pd.DataFrame, ref_time: pd.Timestamp | None = None) -> "DixonColesModel":
        ref_time = ref_time or train["kickoff_utc"].max()
        for lg, g in train.groupby("league"):
            model = self.leagues_.get(lg) or LeagueDixonColes(**self.kw)
            warm = model.params_
            self.leagues_[lg] = model.fit(g, ref_time, warm)
        return self

    def predict_full(self, df: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
        probs, extra = [], []
        for lg, h, a in zip(df["league"], df["home_team"], df["away_team"]):
            m = self.leagues_[lg].score_matrix(h, a)
            probs.append(outcome_probs(m))
            extra.append(derived_markets(m))
        return normalize(np.array(probs)), extra

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_full(df)[0]
