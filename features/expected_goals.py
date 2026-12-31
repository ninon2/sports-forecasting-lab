"""Variables xG.

Football-Data ne publie les colonnes HxG/AxG qu'à partir de la saison 2026/27 : sur
l'historique évalué, les variables `*_xgf5` / `*_xga5` (calculées dans `form.py`) sont donc
majoritairement manquantes. Elles sont enregistrées dans le groupe `xg` du registre, exclues
par défaut, et ne pourront être évaluées (ablation) qu'une fois un historique xG horodaté
disponible (ex. StatsBomb Open Data pour certaines compétitions, ou un fournisseur licencié).
"""
from __future__ import annotations

import pandas as pd


def xg_coverage(silver: pd.DataFrame) -> pd.DataFrame:
    """Part des matchs disposant d'xG observés, par championnat et saison."""
    return (silver.assign(has_xg=silver["home_xg"].notna())
            .groupby(["league", "season"])["has_xg"].mean().rename("xg_coverage").reset_index())
