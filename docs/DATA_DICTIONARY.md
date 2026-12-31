# Dictionnaire des données

Toutes les heures sont en UTC, sauf `kickoff_local` (heure du Royaume-Uni, telle que publiée par Football-Data).

**Statuts d'horodatage :**
- `observed` : connu exactement ;
- `estimated` : déduit d'une règle documentée ;
- `observed_timestamp` : instant réel du téléchargement (mode live) ;
- `missing` : absent ;
- `published_after_horizon` : publié après l'instant de prévision, donc **exclu**.

## 1. Couche RAW — `data/raw/football_data/`

| Élément | Description |
|---|---|
| `<saison>/<championnat>_<sha12>.csv` | Fichier CSV tel que téléchargé, jamais modifié. Le nom contient l'empreinte SHA-256 |
| `fixtures/fixtures_<sha12>.csv` | Calendrier des matchs à venir, avec cotes |
| `manifest.jsonl` | Une ligne par téléchargement : `source_id`, `league`, `season`, `url`, `path`, `sha256`, `bytes`, `ingested_at` |

## 2. Couche BRONZE — `data/bronze/*.parquet`

Colonnes d'origine de Football-Data, toutes en texte, sans transformation métier. S'y ajoutent `league`, `season`, `source_id`, `raw_sha256`, `ingested_at` et `raw_row` (numéro de ligne dans le fichier brut).

## 3. Couche SILVER — `data/silver/matches.parquet` (une ligne par match)

| Colonne | Signification | Source / règle | Horodatage |
|---|---|---|---|
| `match_id` | `<championnat>-<saison>-<AAAAMMJJ>-<domicile>-<extérieur>` | Construit | — |
| `league`, `season` | Code du championnat (E0, D2…) et saison (ex. `2526`) | Fichier | — |
| `home_team`, `away_team` | Noms normalisés (`configs/team_aliases.yaml`) | Fichier | — |
| `kickoff_local` / `kickoff_utc` | Coup d'envoi, heure UK / UTC | `Date` + `Time`. Sans `Time` (avant 2019/20) : 15h00 | `kickoff_time_status` = `observed` ou `estimated` |
| `home_goals`, `away_goals`, `result` | Score final et résultat H/D/A | `FTHG`, `FTAG`, `FTR` | `result_published_at` = coup d'envoi + 2h30 (estimé) ; `result_status` |
| `home_shots`, `away_shots`, `home_sot`, `away_sot` | Tirs et tirs cadrés | `HS`, `AS`, `HST`, `AST` | Comme le résultat |
| `home_xg`, `away_xg` | Expected goals | `HxG`, `AxG` (seulement depuis 2026/27) | `xg_status` |
| `odds_pre_avg_{H,D,A}` | Cotes moyennes « pré-clôture » | `Avg*`, sinon `BbAv*` | `odds_pre_published_at` = dernier mardi ou vendredi 15h UK avant le match (estimé) ; `odds_pre_status` |
| `odds_pre_max_{H,D,A}` | Meilleure cote du marché (borne optimiste) | `Max*`, sinon `BbMx*` | Comme ci-dessus |
| `odds_pre_pin_{H,D,A}` | Cotes Pinnacle pré-clôture | `PS*` | Comme ci-dessus |
| `odds_close_avg_*`, `odds_close_pin_*` | Cotes de clôture : moyenne du marché, Pinnacle | `AvgC*`, `PSC*` | Au coup d'envoi |
| `odds_close_{H,D,A}` | Clôture de référence (moyenne, sinon Pinnacle), avec `odds_close_source` | Construit | `odds_close_published_at` = coup d'envoi, donc **benchmark uniquement** |
| `odds_pre_avg_over25`, `odds_pre_avg_under25` | Cotes plus/moins de 2,5 buts | `Avg>2.5`, `Avg<2.5` (ou `BbAv`) | Comme les cotes pré-clôture |
| `source_id`, `raw_sha256`, `ingested_at`, `raw_row` | Traçabilité jusqu'au fichier brut | — | `ingested_at` observé |

## 4. Couche GOLD — `data/gold/match_features.parquet` (variables figées à `prediction_time`)

Règle générale : chaque variable ne lit que des informations publiées au plus tard à `prediction_time`. `feature_info_cutoff` donne l'horodatage de la dernière information utilisée ; l'audit vérifie que `feature_info_cutoff <= prediction_time`.

| Groupe (`features.groups`) | Colonnes | Calcul |
|---|---|---|
| — | `prediction_time` | Coup d'envoi − horizon (H-1 par défaut), instant de relevé des cotes, ou instant imposé (live) |
| `elo` | `home_elo`, `away_elo`, `elo_diff`, `elo_exp_home` | Elo avec écart de buts, K = 20, avantage du terrain de 60. Commun aux deux divisions d'un pays si `elo.pool: country` |
| `promotion` | `home_tier_move`, `away_tier_move` | +1 promu, −1 relégué, 0 inchangé, NaN si inconnu |
| `pi_ratings` | `home_pi_home`, `away_pi_away`, `diff_pi` | Pi-ratings : note domicile du receveur, note extérieur du visiteur, écart de buts attendu |
| `season_stakes` | `{home,away}_games_left`, `_gap_top`, `_releg_margin`, `_title_alive`, `_releg_threat`, `_dead_rubber`, `diff_gap_top`, `diff_releg_margin` | Classement reconstruit avec les résultats publiés. « Plus rien à jouer » = titre impossible, aucune menace de relégation, 10 matchs restants au plus |
| `form_goals` | `{side}_gf{n}`, `_ga{n}`, `diff_gd{n}` (n = 5, 10) | Moyennes sur les n derniers matchs |
| `form_shots` | `{side}_sotf{n}`, `_sota{n}`, `diff_sotd{n}` | Tirs cadrés pour et contre |
| `form_points` | `{side}_pts{n}`, `diff_pts{n}` | Points par match |
| `venue_form` | `{side}_venue_gf`, `_venue_ga`, `diff_venue_gd` | 5 derniers matchs au même lieu (domicile pour le receveur, extérieur pour le visiteur) |
| `rest` | `{side}_rest_days`, `diff_rest_days` | Jours depuis le dernier match, plafonnés à 21 |
| `season_context` | `{side}_n_season` | Matchs joués dans la saison |
| `xg` | `{side}_xgf5`, `_xga5` | xG moyens sur 5 matchs. **Exclu** : historique absent avant 2026/27 |
| `market` | `mkt_p_{H,D,A}` | Probabilités implicites pré-clôture (marge retirée proportionnellement), NaN si publiées après l'horizon. **Pas une variable des modèles purs** |
| — | `mkt_overround`, `mkt_status`, `mkt_p_over25` | Marge, disponibilité à l'horizon, P(+2,5 buts) implicite |
| benchmark | `bench_close_p_{H,D,A}` | Probabilités de clôture. **Jamais utilisées comme variable** (préfixe interdit) |
| contrôle | `{side}_n_hist`, `has_min_history` | Nombre de matchs connus ; au moins 3 requis pour entraîner les modèles tabulaires |
| cible | `result`, `y` (0 = H, 1 = D, 2 = A), `home_goals`, `away_goals` | Uniquement pour l'entraînement et l'évaluation |

## 5. Prévisions — `reports/runs/<run>/predictions.parquet`

| Colonnes | Signification |
|---|---|
| `p_<modèle>_{H,D,A}` | Probabilités hors échantillon. Modèles : `freq`, `elo_logit`, `dixon_coles`, `logreg`, `lgbm`, `catboost`, `ensemble`, `ensemble_cal`, `blend_market`, `market_open`, `market_close` |
| `block_id`, `block_index`, `train_cutoff`, `n_train`, `train_max_result_published_at` | Bloc walk-forward et données d'entraînement utilisées |
| `dc_p_over25`, `dc_p_btts`, `dc_p_{H,D,A}_over25`, `dc_p_H_btts` | Marchés dérivés et probabilités jointes intra-match (Dixon-Coles) |
| `dc_top_scores`, `dc_score_distribution` | 3 scores les plus probables ; distribution complète (scores avec une probabilité d'au moins 0,5 %) |
| `uncertainty_disagreement`, `uncertainty_max_gap_home` | Désaccord entre les modèles de l'ensemble |
| `logreg_explanation` | 3 variables qui pèsent le plus dans le logit domicile/extérieur |
| `ci80_logreg_{H,D,A}_{low,high}` (live) | Intervalle à 80 % par bootstrap des semaines d'entraînement |

## 6. Registre live — `reports/live/ledger.parquet`

Mêmes colonnes que les prévisions, plus `mode` (`live` ou `as_of`), `run_id` et `prediction_time`. Le registre est append-only : seule l'entrée la plus récente émise avant le coup d'envoi est notée. Seul le mode `live` constitue une preuve prospective.
