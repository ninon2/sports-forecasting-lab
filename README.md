# Sports Forecasting Lab

[![CI](https://github.com/ninon2/sports-forecasting-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ninon2/sports-forecasting-lab/actions/workflows/ci.yml)

*Laboratoire de prévision probabiliste : football, Loto Foot et loteries FDJ. Python, pandas, scikit-learn, LightGBM, Streamlit.*

> **Résultat principal : aucun modèle ne bat le marché des paris de façon démontrée.** Le projet montre comment l'établir
> proprement : validation glissante, tests de fuite temporelle, audit statistique, suivi prospectif.

**Données :** elles ne sont pas incluses. Chaque module les retélécharge depuis les sources publiques (Football-Data,
API-Football, The Odds API, FDJ). Clés d'API dans `~/.config/sports-ai-lab/` (droits 600), jamais dans le dépôt.
Les données FDJ sont réservées à un usage personnel.

Laboratoire de recherche **probabiliste** sur le football. Le dépôt reproduit une évaluation
historique complète et auditable : données horodatées, variables sans fuite temporelle,
modèles comparés en walk-forward, calibration, audit indépendant et simulation **fictive**.

> Aucun pari réel n'est exécuté et aucun connecteur vers un opérateur n'existe. Les gains
> simulés décrivent le passé et ne constituent pas une promesse de revenus.

## Utilisation quotidienne

```bash
./lancer.sh                    # met à jour les prévisions et ouvre le tableau de bord (localhost:8517)
python -m agents.picks         # réécrit reports/live/pronostics.md
```

Les pronostics classent les matchs à venir par probabilité et affichent la réussite **et** le rendement
observés sur l'historique. Une forte réussite ne veut pas dire un gain : aucune tranche n'a de rendement positif démontré.

### Loteries FDJ (page « Loteries » du tableau de bord)

```bash
python -m agents.loterie       # archives officielles -> reports/loterie/rapport.md
```

Aucun numéro n'est prédit : les tirages sont aléatoires. Le module calcule la valeur moyenne d'une grille selon le
jackpot, repère les tirages où le jackpot est redistribué (Crescendo du samedi 19 h, Grand Loto) et propose des
numéros peu joués. Prix et règles sont dans `GAMES` (`agents/loterie.py`) : à mettre à jour si FDJ les change.

### EuroMillions et Keno (pages du tableau de bord)

```bash
python -m agents.euromillions  # -> reports/euromillions/rapport.md
python -m agents.keno          # -> reports/keno/rapport.md
```

EuroMillions : valeur d'une grille selon le jackpot, option Étoile+, numéros et étoiles peu joués, testés sur des tirages
non utilisés pour l'apprentissage. Keno : retour exact de chaque formule (gains fixes, aucun numéro préférable).
Les tableaux de gains sont recopiés des règlements (`TABLE`, `RULE_DATE`) : une alerte s'affiche si FDJ en publie un nouveau.

### Loto Foot et jeux à gratter (pages du tableau de bord)

```bash
python -m agents.lotofoot      # grilles ouvertes -> reports/lotofoot/rapport.md
python -m agents.grattage      # tickets en vente -> reports/grattage/rapport.md (nécessite pdftotext)
```

Loto Foot : compare les cotes FDJ à la répartition publiée des joueurs et cherche les colonnes probables mais peu jouées.
La valeur affichée est **théorique** : les conseils sont archivés avant clôture (`data/raw/lotofoot/archive.parquet`), puis
notés ; conclure demande environ 150 grilles. Jeux à gratter : retour exact au lancement, d'après les règlements ;
aucun ticket n'est favorable et FDJ ne publie pas les lots restants. Données FDJ : usage personnel, ne pas republier.

### Tâches automatiques (systemd utilisateur)

```bash
scripts/install_timers.sh      # remplace @PROJECT_DIR@ par le chemin du projet, installe et active les timers
systemctl --user --failed      # doit être vide
```

Chaque tâche attend le réseau et réessaie (15 min, 4 essais au plus sur 6 h) en cas d'échec.
Si le dossier du projet change de place, relancez `scripts/install_timers.sh`.

## Qualité, sécurité et déploiement

| Domaine | Mise en œuvre |
|---|---|
| CI (GitHub Actions) | Secrets (gitleaks), lint (ruff), 117 tests sur Python 3.11 et 3.12 (dont les 6 pages du tableau de bord), analyse du code (bandit), dépendances et IaC (trivy), Terraform validé, image Docker construite, démarrée, scannée, avec SBOM |
| Conteneur | `Dockerfile` multi-étapes, image figée par empreinte, utilisateur non root ; `compose.yaml` en lecture seule, sans capacités, sur 127.0.0.1 |
| Cloud | `infra/terraform/` : S3 chiffré par KMS, registre ECR immuable, rôle IAM pour la CI par OIDC (aucune clé permanente) |
| Sécurité | `SECURITY.md` : contrôles, exceptions datées, réglages GitHub recommandés |
| IA | `docs/MODEL_CARD.md` : usage prévu, données, protocole d'évaluation, résultats, limites |

```bash
make help          # liste des commandes
make check         # lint, tests et analyse de sécurité (après make install)
make docker-up     # tableau de bord en conteneur sur http://localhost:8517
make tf-check      # format et validité du code Terraform
```

## Démarrage

```bash
pip install -e ".[dashboard,dev]"        # ou : pip install -r requirements.txt

python -m pytest                          # 117 tests, sans réseau (6 ne tournent qu'avec les données locales)
python -m agents.orchestrator --config configs/quick.yaml --skip-robustness   # ~1 min
python -m agents.orchestrator             # run complet : 5 championnats x 9 saisons, avec ablation (~10-15 min)
python -m agents.orchestrator --offline   # rejoue à partir des fichiers bruts déjà téléchargés
streamlit run dashboard/app.py            # dashboard de recherche

# Autres expériences (même protocole)
python -m agents.orchestrator --config configs/secondary.yaml    # deuxièmes divisions
python -m agents.orchestrator --config configs/preclosing.yaml   # prévision au relevé des cotes + mouvement des cotes

# Matchs à venir et suivi prospectif
python -m agents.live predict                            # prochains 7 jours (fixtures.csv de Football-Data)
python -m agents.live predict --as-of 2026-11-06T16:00   # voyage dans le temps (vérification)
python -m agents.live score                              # note les prévisions archivées → reports/live/suivi.md (statut, écart cumulé)
```

## Détecteur d'écarts entre bookmakers (suivi fictif en temps réel)

```bash
python -m agents.odds_scanner check    # clé ~/.config/sports-ai-lab/oddsapi.key, championnats, bookmakers présents
python -m agents.odds_scanner tick     # timer toutes les 10 min : relevé « signal » quotidien + « clôture » des créneaux signalés
python -m agents.odds_scanner report   # reports/scanner/suivi.md : valeur à la clôture, résultats, verdict
```

La règle a été déclarée avant tout relevé : meilleure cote d'un bookmaker français agréé, au moins 3 % au-dessus de la probabilité Pinnacle sans marge, cote ≤ 6. Le verdict est rendu à partir de 150 signaux, et il faut que l'IC de la valeur à la clôture soit entièrement positif. Consommation estimée : environ 250 crédits par mois (offre gratuite : 500). Aucune mise n'est placée.

## Résultats obtenus (novembre 2026)

| Expérience | Verdict | Détail |
|---|---|---|
| 5 grands championnats, H-1 | aucun avantage démontré | meilleur modèle seul : +0,015 de log loss par rapport au marché ; le mélange modèle + marché ne fait pas mieux que le marché |
| 5 deuxièmes divisions, H-1 | aucun avantage démontré | même écart ; le mélange est même légèrement moins bon que le marché |
| Relevé des cotes pré-clôture → clôture | aucune anticipation | β ≈ 0 : le marché ne bouge pas dans le sens du désaccord du modèle ; CLV des paris sélectionnés négative |
| 10 championnats, Elo par championnat | anticipation partielle, inexploitable | en 2e division, le marché « rattrape » ~3 % du désaccord du modèle (β = +0,032, IC [+0,021 ; +0,043]) ; gain prédictif négligeable |
| Elo commun D1 + D2 (vs Elo par championnat) | **amélioration retenue** | log loss −0,0016 (Elo), −0,0014 (logistique), −0,0028 (LightGBM) ; −0,007 sur les matchs de promus/relégués. Toujours aucun avantage sur le marché. Variable « promu/relégué » non retenue. |

| P1 : pi-ratings + enjeu de saison + CatBoost (vs référence v2) | **non retenu pour l'instant** | Ensemble : −0,0004 (IC [−0,0009 ; +0,0001], non démontré). Pi-ratings : aucun gain à l'ablation (redondants avec l'Elo). Enjeu de saison : utile pour LightGBM seulement (+0,0016). CatBoost : meilleur que LightGBM (−0,0031), égal à la logistique, poids 28 % dans l'ensemble. Le défaut en fin de saison et sur les victoires à l'extérieur persiste. |

| 7 petits championnats (Écosse D1+D2, Belgique, Pays-Bas, Portugal, Turquie, Grèce) | aucun avantage démontré | Même écart que dans les grands championnats (ensemble : +0,012 vs marché). Paris du modèle sans marché : −13 à −14 % (marges plus élevées). Le marché s'améliore davantage jusqu'à la clôture (−0,0056) : l'information décisive arrive tard (compositions). |
| Filtre « consensus » : parier seulement si les 4 modèles voient tous de la valeur (`evaluation/consensus_filter.py`) | aucun avantage démontré | Règle choisie parmi 45 combinaisons sur 2019-2024, puis testée une seule fois. Les 45 combinaisons perdent déjà sur la période d'apprentissage (meilleure : −3,5 %). Test 2024-2026 : −5,4 % sur 311 paris (p = 0,77). Petits championnats : −12,9 % sur 623 paris (p = 0,997). Valeur des prix obtenus par rapport à la clôture : négative partout. |
| Écart entre bookmakers : parier chez Bet365/Bwin/William Hill quand ils paient plus que la probabilité Pinnacle sans marge (`evaluation/sharp_value.py`) | aucun avantage démontré | Règle figée sur 2017-2024 : test 2024-2026 à −11 % sur 115 paris (p = 0,63). Exploratoire : les prix pris sont meilleurs que la clôture Pinnacle (+4 à +10 %), mais les résultats restent inférieurs à ce qu'annonce Pinnacle, déjà sur 2 983 paris en développement (−0,3 % au lieu de +4,4 %). L'instantané Football-Data ne suffit pas à valider la stratégie : il faut un suivi en temps réel. |

Configuration de référence actuelle : `configs/reference_v2.yaml` (à utiliser aussi pour `agents.live`).
Comparaison appariée de deux runs : `python -m evaluation.compare_runs <run_ref> <run_candidat> --gold data/gold/match_features.parquet`.

Le premier run de l'expérience pré-clôture a produit un **faux positif** : 18 paris chanceux validés
par un bootstrap inadapté. L'audit décide désormais avec un test sous l'hypothèse nulle « aucun
avantage » (gain avec probabilité 1/cote), une correction de Bonferroni et un minimum de 300 paris.

Chaque run écrit dans `reports/runs/<horodatage>_<nom>/` :

| Fichier | Contenu |
|---|---|
| `report.md` | rapport scientifique et verdict de l'audit |
| `manifest.json` | hash du code, de la configuration et du feature store, versions des bibliothèques, transitions d'état |
| `stages.json` | tous les contrôles automatiques de chaque étape |
| `predictions.parquet` | prévisions hors échantillon de tous les modèles, incertitude, scores probables, explications |
| `audit.json`, `calibration.parquet`, `ablation.parquet`, `stress_tests.parquet`, `strategies.parquet`, … | résultats d'audit |

## Architecture

```
DATA_PENDING → DATA_VALIDATED → MODELED → CALIBRATED → AUDITED → REPORTED   (FAILED si contrôle critique en échec)
```

| Agent | Fichier | Rôle |
|---|---|---|
| 1. Orchestrateur | `agents/orchestrator.py` | Machine à états ; une transition n'a lieu que si tous les contrôles critiques passent. Versionne le code, la configuration et les données, interrompt les analyses invalides et écrit le manifeste. |
| 2. Data Intelligence | `agents/data_agent.py`, `ingestion/`, `features/` | RAW (CSV immuables hachés) → BRONZE → SILVER (normalisé, horodaté) → GOLD (variables à l'instant de prévision) → feature store versionné |
| 3. Predictive Intelligence | `agents/modeling_agent.py`, `models/`, `evaluation/walk_forward.py` | Fréquences, Elo, Dixon-Coles, logistique, LightGBM, ensemble, calibration (température/isotone/auto), mélange avec le marché |
| 4. Independent Audit | `agents/audit_agent.py`, `evaluation/`, `simulation/` | Contrôles de fuite, métriques, bootstrap, ablation, stress tests, simulations. Il peut invalider l'expérience ou conclure « aucun avantage démontré ». |

Aucun LLM n'intervient dans ce prototype. Toutes les probabilités, transformations et métriques
proviennent de code déterministe (seed fixée). Une couche LLM, par exemple LangGraph, pourra
ensuite rédiger les synthèses à partir des objets structurés (`core/schemas.py`), sans jamais
piloter les transitions.

## Garanties contre la fuite temporelle

- Chaque ligne SILVER porte `kickoff_utc` (event_time), `result_published_at`, `odds_pre_published_at`,
  `odds_close_published_at`, `ingested_at`, `source_id`, ainsi que des statuts de disponibilité.
- L'horizon de prévision est configurable (`prediction.horizon_hours_before_kickoff`, H-1 par défaut).
- Les variables GOLD sont produites par un **moteur événementiel** : un résultat n'est visible
  qu'après sa publication, et les cotes ne sont utilisées que si leur relevé précède l'horizon.
- Les cotes de clôture sont publiées au coup d'envoi, donc après l'horizon : elles servent
  **uniquement de benchmark**. Les colonnes interdites sont refusées par `forbidden_features`.
- L'audit vérifie la **troncature** (supprimer le futur ne change aucune variable passée) et le
  **masquage** (effacer les résultats futurs ne change rien). Un test unitaire montre qu'un
  constructeur fautif est bien détecté.
- En walk-forward, chaque bloc est entraîné sur les résultats publiés avant son premier instant
  de prévision. Les poids d'ensemble, le calibrateur et le poids du marché ne sont ajustés que
  sur les prévisions hors échantillon des blocs antérieurs.

## Principes d'évaluation

- Métriques : log loss, Brier, RPS, ECE, courbes de calibration avec IC ; l'exactitude n'est donnée qu'à titre indicatif.
- Références : fréquences, Elo, marché pré-clôture (disponible à l'horizon), marché de clôture (borne haute).
- Comparaisons appariées avec IC par **bootstrap de semaines** (dépendance intra-journée respectée).
- Le modèle principal (`models.primary_model`) et la stratégie financière principale sont
  **déclarés dans la configuration avant le run**. Les autres stratégies sont exploratoires,
  avec une correction de Bonferroni.
- Simulation : paris simples (un par match), combinés limités à des matchs distincts (les
  combinés intra-match sont interdits), stratégies mixtes, mises fixes ou Kelly fractionnaire
  plafonné, drawdown, séries de pertes, CLV, bootstrap des journées et scénario « le marché a raison ».

## Ce qui n'est pas (encore) fait — feuille de route

| Élément du cahier des charges | État | Pourquoi / prochaine étape |
|---|---|---|
| xG | variables prêtes, groupe `xg` exclu | Football-Data ne fournit les xG qu'à partir de 2026/27. Étape suivante : une source xG historique horodatée. |
| Compositions, blessures, suspensions | statut explicite `unavailable` | Aucune source gratuite horodatée historiquement. Une composition officielle à H-6 serait une fuite. |
| Météo (Open-Meteo), ClubElo, StatsBomb | non intégrés | Ajouter des fournisseurs dans `ingestion/providers/`, puis un groupe de variables et une ablation. |
| Glicko, Poisson bivarié, Skellam, modèles bayésiens dynamiques | non implémentés | À n'ajouter que s'ils battent Dixon-Coles hors échantillon |
| Optuna / MLflow / Polars / DuckDB / Pandera | non utilisés | Hyperparamètres fixés à l'avance (pas de sur-optimisation). Suivi déjà assuré par le manifeste et `data/lineage.jsonl`. |
| Prévisions sur matchs à venir | fait (`agents/live.py`) | Registre append-only, notation prospective ; seules les prévisions `live` comptent comme preuve |
| LLM / LangGraph | non | Non nécessaire au moteur. À brancher uniquement pour la synthèse. |

## Limites connues

- L'horodatage des cotes pré-clôture est **estimé** (Football-Data relève les cotes le mardi
  et le vendredi après-midi). Avant 2019/20, l'heure du coup d'envoi est estimée à 15h, et les
  cotes de clôture viennent de Pinnacle au lieu de la moyenne du marché.
- Le délai de publication des résultats est supposé fixe (2h30). Les révisions statistiques ne sont pas tracées par la source.
- Les cotes moyennes ne sont pas toujours exécutables. La variante `max` est une borne optimiste irréaliste.
- Les équipes promues ont un prior faible (Elo -100, Dixon-Coles par quantiles) ; c'est une hypothèse simplificatrice.

## Sources

- Football-Data.co.uk : résultats, statistiques et cotes (usage de recherche ; voir les conditions du site).
- Littérature ayant guidé les priorités : calibration plutôt que précision (NBA, 2024),
  xG + Skellam + calibration isotone (Bundesliga, 2026), fragilité des stratégies ML non filtrées
  (cinq championnats, 2025).

## Licence

Code sous licence MIT (voir `LICENSE`). Elle couvre le code seulement : les données téléchargées restent soumises aux conditions de leurs sources (FDJ, Football-Data, API-Football, The Odds API).
