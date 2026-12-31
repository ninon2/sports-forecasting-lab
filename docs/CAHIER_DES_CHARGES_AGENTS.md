# Cahier des charges complet — Sports AI Research Lab

*Version du 12 novembre 2026. Ce document fusionne le cahier des charges initial, la conversation de cadrage (capital de 300 €, budget de risque de 200 €, simples et combinés, règle de retrait) et une recherche documentaire. Il dit ce que chaque agent doit savoir faire, comment le développer, et tout ce qui peut améliorer les prévisions, avec le niveau de preuve de chaque élément.*

---

## 0. Ce qu'il faut maximiser (à lire en premier)

« Augmenter le taux de réussite » peut vouloir dire trois choses différentes :

| Objectif | Mesure | Piège |
|---|---|---|
| Prédire juste plus souvent | % de matchs bien prédits (accuracy) | Il suffit de toujours choisir le favori : on a souvent raison et on perd de l'argent (voir § 7) |
| Estimer les probabilités mieux que le marché | log loss / RPS comparés aux cotes, sur des matchs jamais vus | C'est le seul objectif qui peut mener à un avantage |
| Gagner de l'argent | ROI, CLV, drawdown, probabilité de ruine | On peut gagner par chance sur peu de paris : il faut un test statistique (§ 6) |

**Ce que nos 9 runs ont montré (novembre 2026) :**
- nos modèles battent largement le hasard et les fréquences historiques ;
- **ils ne battent pas les cotes du marché** à H-1 ;
- en deuxième division, le marché bouge d'environ 2 à 3 % vers notre modèle avant le coup d'envoi : l'information est réelle, mais trop faible pour couvrir la marge.

**D'où vient un avantage, selon la littérature et la pratique ?** Presque toujours d'une **information que le marché n'a pas encore intégrée**, ou d'un **meilleur prix** :
1. **Information plus précoce ou plus fine :** compositions probables, blessures, rotations (§ 3, familles B et C). C'est le levier le plus sérieux, mais il coûte cher en données.
2. **Marchés moins suivis :** divisions inférieures, championnats secondaires, marchés dérivés (§ 3, famille F).
3. **Meilleur prix :** comparer les opérateurs, passer par une bourse de paris à faible commission (§ 3, famille E).
4. **Rigueur :** calibration, sélection, mises (§ 5 à 7). Cela ne crée pas d'avantage, mais évite de le détruire.

Un LLM plus puissant n'apporte aucune de ces informations par lui-même. Son rôle est l'analyse de textes, le code et la synthèse.

---

## 1. Couverture de la conversation de cadrage (état réel au 12/11/2026)

| Exigence | État | Où / ce qui manque |
|---|---|---|
| 4 agents avec rôles séparés | **Fait** | `agents/` (orchestrateur, data, modélisation, audit) |
| Calculs par du code déterministe, non par un LLM | **Fait** | Aucun LLM dans les calculs ; seed fixée |
| L'auditeur peut contester et conclure « aucune preuve d'avantage » | **Fait** | Verdict `AUCUN AVANTAGE DÉMONTRÉ` |
| L'auditeur cherche activement à **réfuter** | **Partiel** | Faits : tests de fuite, test sous hypothèse nulle, Bonferroni, minimum de 300 paris. Manquent : concentration des gains, analyse des échecs (§ 6) |
| Historique horodaté, sans fuite | **Fait** | Moteur événementiel, tests de troncature et de masquage |
| Cotes réellement accessibles au moment considéré | **Partiel** | Horodatage des cotes Football-Data **estimé**. En mode `live`, il est **observé**. Il faudrait des cotes historiques horodatées (§ 4) |
| Baseline marché, Elo, Poisson, ML, calibration, incertitude | **Fait** | Plus Dixon-Coles, LightGBM, ensemble, mélange avec le marché, désaccord entre modèles |
| Walk-forward, log loss, Brier, calibration, comparaison au marché | **Fait** | Plus RPS, ECE, bootstrap par semaines |
| Robustesse multi-périodes et multi-compétitions | **Fait** | Par saison, par championnat, transfert vers un championnat non vu |
| Avantage après marges | **Fait** | Cotes moyennes, variante dégradée −2 %, CLV |
| Paris simples | **Fait** | |
| Combinés de 2 matchs | **Fait** | Combinés intra-match interdits |
| Combinés de 3 et 4 matchs | **Fait (P0)** | `simulation.multiples.legs: [2, 3, 4]` |
| Stratégie mixte | **Fait** | |
| Catégories de cotes (faibles / moyennes / élevées) | **Fait (P0)** | `evaluation/diagnostics.py`, rapport et dashboard |
| Capital fictif de 300 € et budget de perte de 200 € | **Fait (P0)** | `simulation/budget.py` (100 € préservés, jamais misés) |
| Probabilité d'épuiser les 200 € | **Fait (P0)** | Monte-Carlo par bootstrap des journées, durée médiane avant épuisement |
| Règle de retrait de 50 % des bénéfices | **Fait (P0)** | Variantes 0 %, 50 % et 100 % |
| Indicateurs de capital (mises, gains bruts, pertes, retraits, capital exposé, résultat net) | **Fait (P0)** | |
| Distribution sur de nombreuses trajectoires, drawdown | **Fait** | Monte-Carlo, bootstrap des journées, scénario « le marché a raison » |
| Cas de désaccord entre modèles et leurs raisons | **Fait (P0)** | 20 matchs les plus disputés, modèle isolé, qui avait raison |
| Étudier pourquoi des prédictions ont échoué | **Fait (P0)** | Pires erreurs, erreurs par situation comparées au marché |
| Résultats dus à quelques gros gains isolés | **Fait (P0)** | Profit sans les 5 meilleurs tickets ; bloque toute conclusion de rentabilité |
| Simulateur « capital après N défaites » | **Fait (P0)** | Onglet Simulation du dashboard |
| Dashboard | **Fait** | 8 onglets |
| Exécution locale, sans serveur | **Fait** | |
| Jamais de pari réel | **Fait** | Aucun connecteur vers un opérateur |
| Pile technique : MLflow, LangGraph, DuckDB, XGBoost, statsmodels, Python 3.12 | **Partiel** | Remplacés par un manifeste par run, une machine à états, Parquet et LightGBM. Python 3.10 installé |

**Les éléments « Manquant » et « Partiel » qui ne dépendent pas de nouvelles données forment le lot P0 de la feuille de route (§ 8).**

---

## 2. Les quatre agents : ce que chacun doit faire et comment le développer

Principe commun : un agent est un **module Python à entrées et sorties structurées** (`core/schemas.py`). Un LLM éventuel ne sert qu'à lire des textes et rédiger : il ne produit jamais une probabilité et ne déclenche jamais une transition.

### Agent 1 — Orchestrateur (`agents/orchestrator.py`, `agents/live.py`)

**Doit savoir :**
1. Enchaîner `DATA_PENDING → DATA_VALIDATED → MODELED → CALIBRATED → AUDITED → REPORTED`, et passer en `FAILED` si un contrôle critique échoue. **Fait.**
2. Fixer l'instant de prévision : H-N, relevé des cotes, ou « maintenant » en mode live. **Fait.**
3. Refuser toute information publiée après cet instant. **Fait.** Les contrôles sont faits par l'audit.
4. Vérifier la fraîcheur des données. **Fait** (avertissement).
5. Versionner code, configuration, données et feature store. **Fait** (manifeste, hachages).
6. Interrompre une analyse invalide. **Fait.**
7. Exiger une justification chiffrée de chaque probabilité. **Partiel** : explication par la régression logistique et scores probables. À ajouter : la décomposition par modèle dans le rapport.
8. Comparer les modèles et lister les désaccords. **Fait** : 20 matchs les plus disputés, modèle isolé, qui avait raison.
9. Autoriser « données insuffisantes » et « aucun avantage démontré ». **Fait.**
10. **Planifier les prévisions** chaque semaine, puis les noter. **À faire** : tâche planifiée (cron) `predict` le vendredi et `score` le mardi, avec alerte si une source est en panne.
11. **Conserver les décisions de l'utilisateur** : stratégie déclarée à l'avance, budget, règles de retrait. **À faire** : fichier `configs/decisions.yaml` versionné.

**Comment le développer :** la machine à états Python actuelle suffit. LangGraph n'apporterait que l'intégration d'un LLM pour les synthèses : à ajouter seulement si l'on veut un rapport rédigé, en gardant les transitions conditionnées par des tests.

### Agent 2 — Data Intelligence (`agents/data_agent.py`, `ingestion/`, `features/`)

**Doit savoir :**
1. Collecter chaque source en couche RAW immuable (fichier haché + manifeste). **Fait** pour Football-Data et le calendrier.
2. Produire Bronze, puis Silver (normalisé, dédoublonné), puis Gold (variables à l'instant de prévision), puis le feature store versionné. **Fait.**
3. Attacher à chaque donnée `event_time`, `published_at`, `ingested_at`, `source_id` et `availability_status`. **Fait.** Pour les sources sans horodatage, la valeur est estimée et le statut le dit.
4. Contrôler :
   - doublons, matchs reportés, saisons incomplètes, fuseaux horaires, cotes aberrantes, marge du bookmaker, cohérence score/résultat. **Fait.**
   - noms d'équipes : **Partiel** (table d'alias). À faire : détection automatique par similarité et rapprochement entre sources.
5. Rapprocher plusieurs sources (même match, mêmes équipes) avec un taux de correspondance contrôlé. **À faire** dès la deuxième source.
6. Détecter les **statistiques révisées après publication** (comparer deux ingestions successives). **À faire.**
7. Signaler toute variable sans horodatage fiable et la tenir à l'écart des modèles. **Fait** (compositions, blessures, xG).

**Comment ajouter une source** (même recette pour chacune) :
1. `ingestion/providers/<source>.py` avec `fetch()` qui renvoie un `RawRecord` (url, sha256, ingested_at).
2. Un parseur Bronze, puis une normalisation Silver avec ses horodatages de publication.
3. Un module `features/<famille>.py` branché dans le moteur événementiel de `features/builder.py`, en respectant la règle : un événement n'est visible qu'après son `published_at`.
4. Un groupe dans `feature_groups()`.
5. Un test de troncature : supprimer le futur ne change rien au passé.
6. Un run avec et sans le groupe, une comparaison appariée (`evaluation/compare_runs.py`) et une ablation. **On garde le groupe seulement si le gain est significatif.**

### Agent 3 — Predictive Intelligence (`agents/modeling_agent.py`, `models/`, `evaluation/walk_forward.py`)

**Doit savoir :**
1. Entraîner plusieurs familles de modèles en walk-forward (réentraînement mensuel). **Fait** : fréquences, Elo, Dixon-Coles, logistique, LightGBM.
2. Produire pour chaque match :
   - probabilités 1/N/2 dont la somme vaut 1, scores probables, plus/moins de 2,5 buts, les deux équipes marquent : **Fait.**
   - désaccord entre modèles et explication : **Fait.**
   - **intervalle d'incertitude** par match : **À faire** (bootstrap temporel ou ensemble de graines).
3. Ensemble, calibration (température, isotone, sélection automatique) et mélange avec le marché, ajustés uniquement sur le passé. **Fait.**
4. Évaluer d'autres marchés que 1X2 :
   - plus/moins de 2,5 buts : **Fait** (évaluation seulement).
   - handicap asiatique et double chance : **À faire.**
5. Ajouter de nouveaux modèles, chacun validé hors échantillon (§ 5). **À faire.**
6. Limiter la recherche d'hyperparamètres : grille petite et déclarée, sur des blocs d'entraînement uniquement, nombre d'essais journalisé. **Règle en place** (paramètres fixés à l'avance).

**Comment le développer :** chaque modèle est une classe `ProbModel` (`fit`, `predict_proba`) déclarée dans `build_model()`. Ajouter un modèle ne demande ni de toucher à l'audit ni à l'ensemble : il suffit de l'ajouter à `models.base` et `models.ensemble_members` dans la configuration.

### Agent 4 — Independent Audit (`agents/audit_agent.py`, `evaluation/`, `simulation/`)

**Doit savoir — liste de réfutation** (chaque point peut invalider une conclusion) :

| # | Question | État |
|---|---|---|
| 1 | Une information future a-t-elle été utilisée ? (horodatage, troncature, masquage) | Fait |
| 2 | Les cotes utilisées étaient-elles disponibles au moment de la décision ? | Fait (horodatage estimé, signalé) |
| 3 | Le modèle bat-il le marché, avec un intervalle de confiance par bootstrap de semaines ? | Fait |
| 4 | Le résultat tient-il par saison et par championnat ? | Fait |
| 5 | Le résultat tient-il hors des championnats d'entraînement ? | Fait |
| 6 | Chaque variable est-elle utile ? (ablation) | Fait |
| 7 | Le gain financier est-il plus qu'un coup de chance ? (test sous hypothèse nulle, Bonferroni, au moins 300 paris) | Fait |
| 8 | Les prix obtenus battent-ils la clôture (CLV) ? | Fait |
| 9 | Le modèle anticipe-t-il le mouvement des cotes ? | Fait |
| 10 | Le profit vient-il de quelques gros gains ? Profit sans les 5 meilleurs tickets, part du top 1 % | Fait (P0) |
| 11 | Pourquoi les prévisions échouent-elles ? Pires erreurs, erreurs par situation | Fait (P0) |
| 12 | Les résultats dépendent-ils de la tranche de cotes ? | Fait (P0) |
| 13 | Le budget de 200 € survit-il ? Probabilité d'épuisement, effet de la règle de retrait | Fait (P0) |
| 14 | La stratégie a-t-elle été choisie après coup ? Seule la stratégie déclarée à l'avance compte | Fait |
| 15 | La performance se dégrade-t-elle récemment ? | Partiel (P0) : écart avec le marché par trimestre ; alerte automatique à faire |
| 16 | Les prévisions live tiennent-elles leurs promesses ? (registre, notation prospective) | Fait (mécanisme) ; preuve à accumuler |

---

## 3. Catalogue exhaustif des leviers prédictifs

Lecture des colonnes :
- **Preuve :** ●●● études concordantes ; ●● une étude sérieuse ou un consensus de praticiens ; ● indice faible ou non vérifié.
- **Horodatable :** existe-t-il une source qui permet de savoir *quand* l'information était connue, condition pour un backtest honnête ?
- **État :** ce qui est déjà fait dans le projet.

### Famille A — Force des équipes (déjà riche)

| Levier | Preuve | Source | Horodatable | État | Remarque |
|---|---|---|---|---|---|
| Elo avec écart de buts, avantage du terrain | ●●● | Résultats | Oui | **Fait** | Utile à l'ablation |
| Elo commun D1 + D2 (promus et relégués) | ●● (notre test) | Résultats | Oui | **Fait** | Gain significatif sur les promus |
| **Écart entre divisions estimé par pays** | ● | Résultats | Oui | **À faire (P1)** | Corrigerait le recul observé en Premier League |
| **Pi-ratings** (Constantinou & Fenton) | ●●● | Résultats | Oui | **À faire (P1)** | Meilleures variables pour le boosting dans plusieurs études ; CatBoost + pi-ratings en tête du benchmark 2017 |
| Berrar ratings, Glicko-2, ratings domicile/extérieur séparés | ●● | Résultats | Oui | À faire (P2) | |
| Ratings mis à jour sur les xG plutôt que les buts | ●● | xG | Seulement depuis 2026/27 (Football-Data) | À faire dès qu'il y a assez d'historique | xG moins bruité que les buts |
| Valeur marchande de l'effectif (Transfermarkt) | ●● (forte en sélections nationales, mitigée en clubs) | Transfermarkt | Partiel (dates de mise à jour) | À étudier | Licence et conditions d'utilisation à vérifier ; ne pas aspirer le site sans autorisation |
| Force des clubs incluant les coupes d'Europe (ClubElo) | ●● | ClubElo | Oui (notes datées) | **Bloqué** | API en panne (502) et site fermé aux accès automatiques (403) le 12/11/2026 |

### Famille B — Joueurs et compositions (le plus gros potentiel, le plus cher)

| Levier | Preuve | Source | Horodatable | État |
|---|---|---|---|---|
| **Note des joueurs par plus-minus** (moyenne sur le onze de départ) | ●● : équipe + joueurs significativement meilleur que l'un ou l'autre seul (Arntzen & Hvattum, 2021) | Compositions + temps de jeu | Oui si les compositions sont horodatées | **À faire (P2)** ; nécessite une source payante |
| Onze **probable** (J-1) et onze **officiel** (H-1) | ●● (consensus de praticiens) | API-Football, Sportmonks (payants) | L'officiel est publié environ 1 h avant | À faire (P2). Danger : utiliser l'onze officiel dans une prévision à H-6 est une fuite |
| Blessures, suspensions, retours | ●● | API-Football `/injuries`, sites des clubs | Partiel | À faire (P2) |
| Rotations (titulaires laissés au repos) | ●● | Compositions | Oui | À faire (P2) |
| Absences **par rôle** (défensif, créatif, gardien) plutôt qu'en nombre | ● | Compositions + postes | Oui | À faire (P3) |
| Minutes jouées récentes (fatigue individuelle) | ● | Feuilles de match | Oui | À faire (P3) |

### Famille C — Calendrier, charge et contexte

| Levier | Preuve | Source | Horodatable | État |
|---|---|---|---|---|
| Jours de repos, écart de repos | ●● (effet faible) | Calendrier | Oui | **Fait** (non démontré à l'ablation) |
| **Matchs européens en milieu de semaine** | ●● | Calendrier des coupes d'Europe | Oui | **À faire (P1)** : il faut la source des coupes |
| **Distance de déplacement** | ●● (parmi les principaux contributeurs dans une étude ML européenne) | Coordonnées des stades | Oui (statique) | **À faire (P1)** : table stades → coordonnées à constituer et vérifier |
| Changement d'entraîneur | ● (les gains observés s'expliquent surtout par un retour à la moyenne) | Presse, Wikipédia | Oui (date) | À faire (P3), en contrôlant le retour à la moyenne |
| Enjeu de fin de saison (titre, maintien, rien à jouer) | ● | Classement reconstruit | Oui | **À faire (P1)** : calculable depuis nos données |
| Derbies | ● | Liste de derbies | Oui | À faire (P3) |
| Arbitre (cartons, penalties, avantage du terrain) | ● | Football-Data (colonne Referee, Angleterre surtout) | Partiel (désignation 2 à 5 jours avant) | À faire (P2), d'abord pour les cartons |
| Avantage du terrain par équipe et selon le public | ●● (persiste sans public, mais réduit) | Résultats | Oui | **Partiel** ; à faire : variable par équipe |
| Matchs à huis clos (2020-21) | ●● | Dates | Oui | À faire (P2) : drapeau ou exclusion des saisons Covid |

### Famille D — Conditions extérieures

| Levier | Preuve | Source | Horodatable | État |
|---|---|---|---|---|
| Météo (pluie, vent, température) | ● (effets faibles, surtout sur le nombre de buts) | Open-Meteo : historique depuis 1940, gratuit pour un usage non commercial, licence CC BY 4.0 | Oui (prévisions archivées) | À faire (P2), surtout pour plus/moins de 2,5 buts. Nécessite les coordonnées des stades (comme la distance de déplacement) |
| Altitude, pelouse synthétique | ● | Table des stades | Oui | À faire (P3) |

### Famille E — Marché (là où se trouve souvent l'avantage pratique)

| Levier | Preuve | Source | Horodatable | État |
|---|---|---|---|---|
| Probabilités implicites à l'ouverture et à la clôture | ●●● | Football-Data | Estimé | **Fait** |
| **Biais favori/outsider** et retrait de marge de Shin ou « power » au lieu du proportionnel | ●● (biais présent ; le nul se comporte différemment) | Cotes | Oui | **À faire (P1)** : tester les méthodes comme benchmarks et comme variables |
| **Dispersion entre opérateurs** (écart entre cote max et cote moyenne, Pinnacle face aux autres) | ●● | Football-Data (Max, Avg, Pinnacle) | Estimé | **À faire (P1)** : données déjà disponibles |
| **Pinnacle comme référence « sharp »** | ●● (cotes réputées les plus efficaces, mais un biais favori/outsider y est aussi mesuré) | Football-Data (PSH, PSCH) | Estimé | **À faire (P1)** |
| **Meilleur prix disponible (comparer les opérateurs)** | ●●● (mécanique) | Plusieurs opérateurs | Oui en live | **À faire (P1)**, en simulation uniquement |
| Mouvement des cotes (vitesse, direction) | ●● | Snapshots horodatés (The Odds API depuis 2020, payant ; Betfair) | Oui | À faire (P2) |
| Bourse de paris (marge faible, volumes) | ●● | Betfair : historique gratuit à la minute sans volume ; payant à la seconde ou au 50 ms | Oui | À faire (P2) |

### Famille F — Choix du marché et du championnat

| Levier | Preuve | État |
|---|---|---|
| Deuxièmes divisions | Notre test : pas d'avantage, petit signal de mouvement | **Fait** |
| **Troisièmes divisions et petits championnats** (Football-Data couvre notamment l'Écosse, la Belgique, les Pays-Bas, le Portugal, la Turquie, la Grèce) | ● (marchés moins suivis, mais cotes de moins bonne qualité) | **À faire (P1)** : une ligne de configuration |
| Plus/moins de 2,5 buts | Notre test : le marché bat Dixon-Coles | Fait (évaluation) |
| Handicap asiatique (marge plus faible) | ●● | À faire (P2) : colonnes AH déjà dans Football-Data |
| Nuls (souvent mal estimés par les modèles) | ●● | À faire (P2) : modèle spécialisé ou ajustement de corrélation (Dixon-Coles) |

### Famille G — Qualité de l'information (méta-variables)

| Levier | État |
|---|---|
| Fraîcheur de chaque donnée, part de valeurs manquantes, statut estimé ou observé | Fait (statuts) ; à faire : utiliser ces informations comme variables de fiabilité et pour exclure des paris |
| Désaccord entre modèles comme filtre (ne parier que si les modèles sont d'accord) | **Testé (14/11/2026) : aucun avantage** — 45 règles perdantes dès le développement ; test unique −5,4 % (311 paris) et −12,9 % petits championnats (623), CLV négative |
| Nombre de matchs de l'équipe dans l'historique (fiabilité des ratings) | Fait (`n_hist`) |

### Ce qu'il ne faut PAS utiliser comme vérité

Les tipsters, les « matchs sûrs », les forums sans historique vérifiable et les captures de tickets gagnants : on n'y voit que les gagnants. Ces informations peuvent être enregistrées comme hypothèses horodatées, puis évaluées comme n'importe quel modèle. Un mot sur l'aspiration de sites (Understat, FBref, Transfermarkt, OddsPortal) : vérifier d'abord les conditions d'utilisation. FBref a d'ailleurs perdu ses statistiques avancées Opta à la suite d'une rupture de contrat.

---

## 4. Sources de données

| Source | Contenu | Accès | Horodatage | Statut |
|---|---|---|---|---|
| Football-Data.co.uk | Résultats, tirs, cartons, arbitre, cotes de plus de 10 opérateurs (ouverture et clôture), xG depuis 2026/27 | Gratuit (CSV) | Estimé (relevé mardi et vendredi) | **Intégré** |
| Calendrier Football-Data (`fixtures.csv`) | Matchs à venir et cotes | Gratuit | Observé (au téléchargement) | **Intégré** |
| ClubElo | Ratings datés, coupes d'Europe comprises | Gratuit | Oui | **Bloqué** (panne ou refus) |
| Open-Meteo | Météo historique et prévisions | Gratuit, usage non commercial, licence CC BY 4.0 | Oui | Prêt à intégrer ; manque la table des stades |
| StatsBomb Open Data | Événements détaillés (tirs, passes) | Gratuit, usage non commercial | Oui | Peu utile : peu de saisons complètes sur notre période |
| OpenLigaDB | Résultats et calendrier de Bundesliga | Gratuit | Partiel | Redondant |
| API-Football | Compositions, blessures, cotes, plus de 900 championnats | Payant (environ 19 $/mois selon des tiers, à vérifier) | Partiel | **Candidat P2** pour les familles B et C |
| Sportmonks | Équivalent, plus complet | Payant | Partiel | Alternative |
| The Odds API | Cotes en direct et historiques (snapshots depuis 2020) | Payant | Oui | **Candidat P2** pour la famille E |
| Betfair historique | Cotes de la bourse | Gratuit à la minute ; payant à la seconde ou au 50 ms | Oui | Candidat P2 |
| Transfermarkt | Valeurs marchandes, blessures | Site web (conditions à vérifier) | Partiel | À étudier |

**Budget :** le projet n'a besoin d'aucune dépense pour P0 et P1. Pour P2, une API de compositions et une API de cotes coûtent quelques dizaines d'euros par mois. **Ne pas y toucher tant que les gains de P1 n'ont pas été mesurés**, et jamais sur le budget de risque de 200 €.

---

## 5. Modèles à ajouter (Agent 3)

| Modèle | Pourquoi | Priorité |
|---|---|---|
| CatBoost sur pi-ratings | Meilleur résultat publié au Soccer Prediction Challenge | P1 (installer `catboost`) |
| XGBoost | Demandé dans le cahier des charges ; alternative à LightGBM | P2 |
| Poisson bivarié (Karlis-Ntzoufras), Skellam | Meilleure modélisation des nuls et de l'écart de buts ; Skellam utilisé dans l'étude Bundesliga 2026 | P2 |
| Modèle dynamique bayésien (forces qui varient dans le temps) | Suit l'évolution des équipes sans fenêtre arbitraire | P3 |
| Random Forest | Diversité dans l'ensemble | P3 |
| Modèle de joueurs (plus-minus) | Voir famille B | P2, nécessite des données |
| Modèle spécialisé « nul » | Les nuls sont les plus mal prédits | P2 |
| Incertitude par match (bootstrap temporel) | Exigence du cahier des charges | P1 |
| Corriger la logistique (variables non-écarts ignorées) | Fait : promotion et avancement de saison inclus | P0 fait |

**Paramètres à explorer** (petite grille déclarée, validation chronologique uniquement, nombre d'essais journalisé) :
- K de l'Elo, avantage du terrain, régression de saison ;
- fenêtres de forme (3, 5, 10) ;
- décroissance temporelle de Dixon-Coles (ξ) ;
- régularisation ;
- profondeur des arbres ;
- méthode de calibration ;
- méthode de retrait de la marge (proportionnelle, Shin, power) ;
- seuil de valeur et cotes minimum et maximum (stratégie).

---

## 6. Règles d'audit financier (§ 2, Agent 4)

- **Une seule stratégie compte : celle déclarée avant le run.** Les autres sont exploratoires et corrigées par Bonferroni.
- **Aucune conclusion financière sous 300 paris.**
- **Test sous l'hypothèse nulle** : un parieur sans avantage gagne avec une probabilité de 1/cote.
- **La CLV doit être positive** pour croire à un rendement positif.
- **À ajouter :**
  - profit sans les 5 meilleurs tickets ;
  - résultats par tranche de cotes (moins de 1,8 ; 1,8 à 3 ; plus de 3) ;
  - stabilité par trimestre ;
  - analyse des pires erreurs.

---

## 7. Simulation financière conforme au cadrage (Agent 4) — implémentée (P0)

| Paramètre | Valeur |
|---|---|
| Capital fictif | 300 € (100 € préservés, jamais misés) |
| Budget de risque | 200 € ; « ruine » = budget épuisé ; arrêt immédiat |
| Règle de retrait | 50 % de chaque bénéfice net mis de côté définitivement (variantes : 0 %, 50 %, 100 %) |
| Mises | Fixes (2, 5, 10 €) ou Kelly fractionnaire plafonné |
| Tickets | Simples ; combinés de 2, 3 et 4 matchs ; mixtes ; par tranche de cotes |
| Indicateurs | Apports, gains bruts, pertes cumulées, bénéfices retirés, capital exposé, résultat net ; probabilité d'épuiser les 200 € ; durée médiane avant épuisement ; drawdown |
| Trajectoires | Bootstrap des journées réelles + scénarios « le modèle a raison » et « le marché a raison » |
| Simulateur | Dashboard : capital restant après N défaites selon la mise |

Rappel du cadrage : même avec une espérance de +5 %, gagner 100 € demande environ 2 000 € de mises cumulées en moyenne, avec de longues séries de pertes possibles. La simulation rendra ce point visible.

---

## 8. Feuille de route priorisée

**P0 — conformité au cadrage, sans nouvelles données — FAIT le 12/11/2026, sauf l'alerte de dérive**
1. Simulation 300 € / 200 €, règle de retrait, indicateurs de capital, probabilité d'épuisement.
2. Combinés de 3 et 4 matchs, tranches de cotes.
3. Audit : concentration des gains, analyse des échecs, section des désaccords, dérive récente.
4. Correction de la logistique (variables non-écarts).
5. Simulateur « N défaites » dans le dashboard.

**P1 — leviers gratuits (3 à 5 jours)**
1. Pi-ratings + CatBoost.
2. Variables de marché : dispersion entre opérateurs, Pinnacle face à la moyenne, retrait de marge Shin ou power.
3. Enjeu de fin de saison (classement reconstruit).
4. Écart entre divisions estimé par pays.
5. Table des stades : distance de déplacement, puis météo Open-Meteo.
6. Troisièmes divisions et championnats secondaires (Écosse, Belgique, Pays-Bas, Portugal, Turquie, Grèce).
7. Filtre de désaccord entre modèles ; incertitude par match.
8. Planification hebdomadaire de `predict` et `score`.

**Bilan P1 du 14/11/2026** (run `p1_candidate` comparé à `reference_v2`) : pi-ratings **rejetés** (aucun gain, redondants avec l'Elo). Enjeu de saison **utile pour LightGBM seulement**. CatBoost **meilleur que LightGBM** mais sans gain démontré pour l'ensemble. Le modèle de prévision reste `reference_v2`. Faits aussi : distribution complète des scores, probabilités jointes intra-match, intervalles bootstrap en mode live, dictionnaire des données, tâches planifiées (systemd, mardi/vendredi prévision, lundi/jeudi notation).

**P1 bis — écarts restants avec le cahier des charges initial (§ 5 à 10), sans nouvelles données**
1. **Distribution complète des scores** par match (matrice 0-10 × 0-10 de Dixon-Coles), pas seulement les 3 scores les plus probables.
2. **Intervalle d'incertitude par probabilité** : bootstrap temporel de l'entraînement, ou ensemble de graines, avec un intervalle à 80 % ou 95 % affiché par match.
3. **Combinés intra-match modélisés** au lieu d'être interdits : probabilité jointe tirée de la matrice des scores (ex. « domicile gagne ET plus de 2,5 buts »), puis comparaison avec le produit naïf pour montrer l'erreur.
4. **Recherche d'hyperparamètres limitée et déclarée** : petite grille (fenêtres de forme, ξ, K de l'Elo, régularisation, profondeur, interactions, méthode de calibration), réglée uniquement sur les blocs de validation antérieurs, avec le nombre d'essais journalisé et pénalisé dans l'audit.
5. **Sélection automatique de variables dans chaque fenêtre d'entraînement** (et non sur tout l'historique).
6. **Forme corrigée de la force des adversaires** (buts et tirs pondérés par l'Elo de l'adversaire).
7. **Alerte de changement de régime** : écart glissant sur 3 mois avec le marché ; alerte si la dégradation est significative ; réentraînement uniquement selon une règle fixée à l'avance.
8. **Filtre « désaccord entre modèles »** testé comme règle de sélection des paris. **Fait : aucun avantage** (`evaluation/consensus_filter.py`).
9. **Dictionnaire des données** (`docs/DATA_DICTIONARY.md`) : chaque colonne Silver et Gold avec sa source, son horodatage et son statut.
10. **Sauvegarde des modèles entraînés** (artefacts versionnés par bloc) en plus du hash du code et de la configuration.
11. Option pile technique : XGBoost, statsmodels (tests GLM), Plotly ; MLflow et Optuna seulement si la recherche d'hyperparamètres (point 4) le justifie.

**P2 — données payantes, seulement si P1 justifie l'effort**
Compositions et blessures (API-Football ou Sportmonks), notes de joueurs, cotes horodatées (The Odds API ou Betfair), handicap asiatique, Poisson bivarié, modèle « nul ».

**P3 — exploratoire**
Changement d'entraîneur, derbies, altitude, modèles bayésiens dynamiques, réseaux de neurones (seulement avec des données adaptées).

**Critère de passage d'une étape à l'autre :** gain significatif hors échantillon (comparaison appariée, IC à 95 %), sans fuite. Sinon, l'élément est documenté comme « non retenu ».

---

## 9. Sources consultées

- Machine learning et prédiction du football (revue) : https://arxiv.org/pdf/2403.07669
- Pi-ratings et boosting (Soccer Prediction Challenge 2023) : https://link.springer.com/article/10.1007/s10994-024-06608-w — https://arxiv.org/html/2309.14807
- Comparaison CatBoost / pi-ratings (synthèse) : https://thexgfootballclub.substack.com/p/which-machine-learning-models-perform
- Pi-rating (Constantinou & Fenton) : https://www.degruyterbrill.com/document/doi/10.1515/jqas-2012-0036/html — pi-football : https://core.ac.uk/download/77039393.pdf
- Bundesliga, xG + Skellam + calibration isotone (2026) : https://sponet.de/sponet/Record/4097217?lng=en
- Revue systématique ML et paris : https://arxiv.org/pdf/2410.21484
- Équipes et notes de joueurs (Arntzen & Hvattum) : https://himolde.brage.unit.no/himolde-xmlui/handle/11250/3036758
- Biais favori/outsider et efficience : https://www.researchgate.net/publication/4920285_The_Favourite-Longshot_Bias_and_Market_Efficiency_in_UK_Football_Betting — https://www.football-data.co.uk/blog/favourite_longshot_bias_revisited_again.php
- Pinnacle comme référence : https://football-data.co.uk/blog/pinnacle_wisdom.php — biais aussi chez Pinnacle : https://www.tandfonline.com/doi/full/10.1080/00036846.2025.2507979
- Méthodes odds-only et retrait de marge (prépublication 2026) : https://arxiv.org/pdf/2604.17194
- Facteurs de résultat en Europe (distance, Elo, repos) : https://ouci.dntb.gov.ua/works/422kAWw4
- Congestion du calendrier : https://go.kitmanlabs.com/rs/633-QEV-085/images/Study_Mid_Week-European_Matches.pdf
- Avantage du terrain sans public : https://phys.org/news/2021-03-home-advantage-persists-european-football.pdf
- Changement d'entraîneur et retour à la moyenne : https://managementpapers.polsl.pl/wp-content/uploads/2025/04/218-Stachniak-Wolak.pdf — https://link.springer.com/article/10.1007/s10645-016-9277-0
- Valeurs Transfermarkt : https://eur.nl/en/news/england-favoured-football-fans-win-european-championship — https://arxiv.org/html/2411.09085v1
- Météo : https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11474995/ — https://www.racingpost.com/sport/kevin-pullein/some-football-forecasts-should-wait-until-you-have-studied-the-weather-forecast/407819
- Open-Meteo (conditions) : https://open-meteo.com/en/terms
- StatsBomb Open Data : https://github.com/statsbomb/open-data
- FBref et la perte des données Opta : https://awfulannouncing.com/soccer/sports-reference-pulls-advanced-data-agreement-violation-dispute.html
- Cotes historiques : https://the-odds-api.com/historical-odds-data/ — Betfair : https://betfair-datascientists.github.io/modelling/dataSources
- API-Football : https://api-football.com
