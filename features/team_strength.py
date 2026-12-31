"""Ratings Elo, mis à jour uniquement lorsque le résultat est publié.

Deux modes de regroupement (`pool`) :
  - `league`  : un Elo indépendant par championnat (une équipe promue repart d'une valeur par défaut) ;
  - `country` : un Elo commun aux divisions d'un même pays. Chaque division a un niveau moyen
    (`initial + tier_offset x (division - 1)`) ; une équipe qui change de division conserve sa note,
    ce qui renseigne sur la force réelle des promus et des relégués.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def goal_diff_multiplier(gd: int) -> float:
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


@dataclass
class EloState:
    initial: float = 1500.0
    k: float = 20.0
    home_advantage: float = 60.0
    new_team_offset: float = -100.0
    season_regression: float = 0.2
    use_goal_diff: bool = True
    first_season: dict[str, str] = field(default_factory=dict)   # league -> première saison observée
    pool: str = "league"
    tier_offset: float = -150.0
    league_meta: dict[str, dict] = field(default_factory=dict)   # league -> {country, tier}
    ratings: dict[tuple[str, str], float] = field(default_factory=dict)
    last_season: dict[tuple[str, str], str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict, first_season: dict[str, str], league_meta: dict | None = None) -> "EloState":
        return cls(cfg.get("initial", 1500), cfg.get("k", 20), cfg.get("home_advantage", 60),
                   cfg.get("new_team_offset", -100), cfg.get("season_regression", 0.2),
                   cfg.get("goal_diff_multiplier", True), first_season=dict(first_season),
                   pool=cfg.get("pool", "league"), tier_offset=cfg.get("tier_offset", -150),
                   league_meta=dict(league_meta or {}))

    def _tier(self, league: str) -> int:
        return int(self.league_meta.get(league, {}).get("tier", 1))

    def _key(self, league: str, team: str) -> tuple[str, str]:
        if self.pool == "country":
            return (self.league_meta.get(league, {}).get("country", league), team)
        return (league, team)

    def tier_mean(self, league: str) -> float:
        if self.pool != "country":
            return self.initial
        return self.initial + self.tier_offset * (self._tier(league) - 1)

    def rating(self, league: str, team: str, season: str) -> float:
        key = self._key(league, team)
        mean = self.tier_mean(league)
        if key not in self.ratings:
            offset = 0.0 if season == self.first_season.get(league) else self.new_team_offset
            self.ratings[key] = mean + offset
            self.last_season[key] = season
        elif self.last_season[key] != season:
            r = self.ratings[key]
            self.ratings[key] = r + self.season_regression * (mean - r)   # vers la moyenne de SA division actuelle
            self.last_season[key] = season
        return self.ratings[key]

    def expected_home(self, r_home: float, r_away: float) -> float:
        return 1.0 / (1.0 + 10 ** (-(r_home + self.home_advantage - r_away) / 400))

    def update(self, league: str, season: str, home: str, away: str, hg: int, ag: int) -> None:
        rh, ra = self.rating(league, home, season), self.rating(league, away, season)
        score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        mult = goal_diff_multiplier(hg - ag) if self.use_goal_diff else 1.0
        delta = self.k * mult * (score - self.expected_home(rh, ra))
        self.ratings[self._key(league, home)] = rh + delta
        self.ratings[self._key(league, away)] = ra - delta
