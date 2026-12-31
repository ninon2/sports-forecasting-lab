"""Disponibilité des joueurs (blessures, suspensions, compositions).

Non implémenté dans ce premier prototype : aucune source gratuite, documentée et
*horodatée historiquement* n'a été intégrée. Utiliser une composition officielle publiée
~1 h avant le coup d'envoi dans une prévision censée être produite à H-6 constituerait une
fuite temporelle. Le module expose un statut explicite plutôt que des valeurs inventées.
"""
from __future__ import annotations

import pandas as pd

STATUS = "unavailable_no_timestamped_source"


def availability_features(gold: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"player_availability_status": STATUS}, index=gold.index)
