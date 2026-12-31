"""Enjeu sportif à l'instant de la prévision, reconstruit à partir des seuls résultats publiés.

Pour chaque équipe : matchs restants, écart avec le leader, marge sur la zone de relégation,
et indicateurs « titre encore possible », « menacé de relégation », « plus rien à jouer ».

Causalité stricte : le nombre d'équipes de la saison est le maximum entre les équipes déjà
apparues dans la saison (événements de prévision passés) et le nombre d'équipes de la saison
précédente du même championnat. Aucune information du calendrier futur n'est lue, ce qui
préserve l'invariance par troncature vérifiée par l'audit.
Approximation : départages (différence de buts) et places européennes ignorés.
"""
from __future__ import annotations

from collections import defaultdict


class SeasonStakes:
    def __init__(self, relegation_spots: dict[str, int], default_spots: int = 3):
        self.spots = relegation_spots
        self.default_spots = default_spots
        self.points: dict[tuple, float] = defaultdict(float)
        self.played: dict[tuple, int] = defaultdict(int)
        self.seen: dict[tuple, set] = defaultdict(set)          # (league, season) -> équipes vues
        self.last_season: dict[str, str] = {}                    # league -> saison courante
        self.prev_n: dict[str, int] = {}                         # league -> nb d'équipes saison précédente

    def register(self, league: str, season: str, team: str) -> None:
        cur = self.last_season.get(league)
        if cur is not None and cur != season and season > cur:
            self.prev_n[league] = len(self.seen[(league, cur)])
            self.last_season[league] = season
        elif cur is None:
            self.last_season[league] = season
        self.seen[(league, season)].add(team)

    def update(self, league: str, season: str, home: str, away: str, hg: int, ag: int) -> None:
        h, a = (league, season, home), (league, season, away)
        self.points[h] += 3 if hg > ag else 1 if hg == ag else 0
        self.points[a] += 3 if ag > hg else 1 if hg == ag else 0
        self.played[h] += 1
        self.played[a] += 1

    def features(self, league: str, season: str, team: str, prefix: str) -> dict:
        seen = self.seen[(league, season)]
        n = max(len(seen), self.prev_n.get(league, 0))
        total_games = 2 * (n - 1) if n > 1 else 0
        pts = sorted((self.points[(league, season, t)] for t in seen), reverse=True)
        pts += [0.0] * (n - len(pts))                            # équipes pas encore apparues : 0 point
        me = self.points[(league, season, team)]
        left = max(total_games - self.played[(league, season, team)], 0)
        spots = self.spots.get(league, self.default_spots)
        leader = pts[0] if pts else 0.0
        releg_line = pts[n - spots] if n > spots else 0.0        # première place relégable
        gap_top = leader - me
        margin = me - releg_line
        title_alive = gap_top <= 3 * left
        releg_threat = margin <= 3 * left
        return {
            f"{prefix}_games_left": left,
            f"{prefix}_gap_top": gap_top,
            f"{prefix}_releg_margin": margin,
            f"{prefix}_title_alive": float(title_alive),
            f"{prefix}_releg_threat": float(releg_threat),
            f"{prefix}_dead_rubber": float(not title_alive and not releg_threat and left <= 10),
        }
