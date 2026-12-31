# Fiche modèle — prévision 1/N/2 des matchs de football

## Usage prévu

Estimer la probabilité de victoire à domicile, de match nul et de victoire à l'extérieur, une heure avant le coup
d'envoi, pour la **recherche** : comparer des modèles entre eux et au marché des paris. **Usage non prévu :** décider de
paris réels. Aucun avantage sur le marché n'a été démontré.

## Données

| Élément | Détail |
|---|---|
| Sources | Football-Data (résultats et cotes), API-Football (compositions, plan gratuit), The Odds API (suivi prospectif) |
| Périmètre principal | 5 grands championnats européens, 9 saisons ; expériences secondaires sur les deuxièmes divisions et 7 petits championnats |
| Horodatage | Chaque variable est calculée avec les seules informations disponibles à l'instant de la prévision |
| Exclusions | Les données ne sont pas redistribuées ; chaque utilisateur les retélécharge |

## Modèles comparés

Fréquences historiques, Elo vers logit, Dixon-Coles, régression logistique, LightGBM, CatBoost (facultatif),
ensemble calibré (température ou régression isotone) et mélange de l'ensemble avec les cotes du marché.

## Évaluation

- **Protocole :** validation glissante (entraînement sur le passé, test sur la période suivante), tests automatiques
  de fuite temporelle (`tests/test_leakage.py`).
- **Métriques :** log loss (principale), score de Brier, RPS, tables de calibration, comparaison appariée par bootstrap.
- **Références :** Elo simple et cotes du marché, à l'ouverture et à la clôture.

## Résultats (novembre 2026)

| Comparaison | Résultat |
|---|---|
| Meilleur modèle seul contre le marché | +0,015 de log loss : **moins bon** que le marché |
| Mélange modèle + marché contre le marché seul | pas de gain démontré |
| Elo commun D1 + D2 contre Elo par championnat | −0,0016 à −0,0028 de log loss : amélioration retenue |
| Stratégies de paris testées une seule fois après sélection | rendements négatifs, non significatifs |

Détail et rapports complets : `README.md`, section « Résultats obtenus ».

## Limites connues

- Le marché intègre des informations tardives (compositions, blessures) que le modèle ne voit pas à H-1.
- Défaut de calibration persistant en fin de saison et sur les victoires à l'extérieur.
- Les cotes utilisées pour l'évaluation historique sont des instantanés : elles ne remplacent pas un suivi en temps réel.

## Suivi en production

Les prévisions des matchs à venir sont archivées avant le coup d'envoi, puis notées (`agents/live.py`). Le verdict n'est
rendu qu'au-delà d'un nombre minimal de matchs, fixé à l'avance, et la règle est déclarée avant les données.

## Risques et précautions

Les jeux d'argent peuvent créer une dépendance. Le projet ne se connecte à aucun opérateur et ne place aucune mise.
Aide en France : Joueurs Info Service, 09 74 75 13 13.
