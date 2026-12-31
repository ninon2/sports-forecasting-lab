import numpy as np
import pandas as pd

from evaluation.probability_metrics import row_brier, row_logloss, row_rps, summarize
from features.market_features import implied_probabilities
from features.team_strength import EloState
from models.calibration.calibrators import Temperature, fit_calibrator
from models.ensembles.ensemble import apply_market_blend, fit_linear_pool
from models.poisson.dixon_coles import LeagueDixonColes, outcome_probs


def test_metrics_known_values():
    p = np.array([[1.0, 0.0, 0.0], [0.5, 0.3, 0.2]])
    y = np.array([0, 2])
    assert np.isclose(row_logloss(p, y)[1], -np.log(0.2))
    assert np.isclose(row_brier(p, y)[0], 0.0)
    assert np.isclose(row_brier(p, y)[1], 0.25 + 0.09 + 0.64)
    # RPS : cumuls (0.5, 0.8) vs (0, 0) -> (0.25 + 0.64) / 2
    assert np.isclose(row_rps(p, y)[1], (0.25 + 0.64) / 2)
    s = summarize(np.array([[0.6, 0.25, 0.15]] * 4), np.array([0, 0, 1, 2]))
    assert s["n"] == 4 and 0 <= s["ece"] <= 1


def test_implied_probabilities_remove_margin():
    p = implied_probabilities(np.array([[2.0, 3.4, 3.8]]))
    assert np.isclose(p.sum(), 1.0)
    assert (p > 0).all()


def test_elo_is_zero_sum_and_rewards_winner():
    elo = EloState(first_season={"L": "2021"})
    before = elo.rating("L", "A", "2021") + elo.rating("L", "B", "2021")
    elo.update("L", "2021", "A", "B", 3, 0)
    assert elo.ratings[("L", "A")] > 1500 > elo.ratings[("L", "B")]
    assert np.isclose(elo.ratings[("L", "A")] + elo.ratings[("L", "B")], before)
    # Équipe apparue après la première saison (promue) : décalage négatif.
    assert elo.rating("L", "C", "2122") == 1400


def test_dixon_coles_probabilities(silver):
    m = LeagueDixonColes(xi=0.002, window_days=2000, ridge=0.01, max_goals=10)
    m.fit(silver, silver["kickoff_utc"].max())
    mat = m.score_matrix("Team0", "Team1")
    assert np.isclose(mat.sum(), 1.0)
    p = outcome_probs(mat)
    assert np.isclose(p.sum(), 1.0)
    assert m.params_[2 * len(m.teams_)] > 0     # avantage du terrain simulé = 0.25
    unknown = outcome_probs(m.score_matrix("Inconnue", "Team1"))
    assert np.isclose(unknown.sum(), 1.0)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    true = rng.dirichlet([3, 2, 3], size=4000)
    y = np.array([rng.choice(3, p=t) for t in true])
    over = np.exp(np.log(true) * 2.5)
    over /= over.sum(axis=1, keepdims=True)
    cal = Temperature().fit(over, y)
    assert cal.T_ > 1.5
    assert row_logloss(cal.transform(over), y).mean() < row_logloss(over, y).mean()
    auto = fit_calibrator(over, y, "auto")
    assert auto.name in {"temperature", "isotonic"}


def test_linear_pool_prefers_better_model():
    rng = np.random.default_rng(1)
    true = rng.dirichlet([3, 2, 3], size=3000)
    y = np.array([rng.choice(3, p=t) for t in true])
    noise = rng.dirichlet([1, 1, 1], size=3000)
    w = fit_linear_pool(np.stack([true, noise]), y)
    assert w[0] > 0.8


def test_market_blend_falls_back_when_market_missing():
    pm = np.array([[0.5, 0.3, 0.2], [0.4, 0.3, 0.3]])
    pk = np.array([[0.6, 0.2, 0.2], [np.nan, np.nan, np.nan]])
    out = apply_market_blend(pm, pk, 1.0)
    assert np.allclose(out[0], pk[0]) and np.allclose(out[1], pm[1])


def test_pooled_elo_keeps_rating_across_divisions():
    meta = {"X1": {"country": "X", "tier": 1}, "X2": {"country": "X", "tier": 2}}
    elo = EloState(first_season={"X1": "2021", "X2": "2021"}, pool="country", tier_offset=-150,
                   league_meta=meta, season_regression=0.0)
    assert elo.rating("X2", "Promu", "2021") == 1350           # moyenne de la division 2
    for _ in range(10):
        elo.update("X2", "2021", "Promu", "Faible", 3, 0)
    r2 = elo.ratings[("X", "Promu")]
    assert elo.rating("X1", "Promu", "2122") == r2              # promu : conserve sa note
    league_mode = EloState(first_season={"X1": "2021"}, league_meta=meta)
    assert league_mode.rating("X1", "Promu", "2122") == 1400   # mode par championnat : valeur par défaut


def test_tier_move_feature(cfg):
    import copy
    from tests.conftest import make_silver
    from features.builder import build_gold
    s1 = make_silver(seasons=("2021", "2122"))
    s2 = s1.copy()
    s2["league"] = "X2"
    s2["home_team"] = s2["home_team"] + "_b"
    s2["away_team"] = s2["away_team"] + "_b"
    s2["match_id"] = s2["match_id"] + "_b"
    # Team0_b passe de la division 2 à la division 1 en 2122.
    for col in ("home_team", "away_team"):
        s1.loc[(s1["season"] == "2122") & (s1[col] == "Team0"), col] = "Team0_b"
    s2 = s2[~((s2["season"] == "2122") & ((s2["home_team"] == "Team0_b") | (s2["away_team"] == "Team0_b")))]
    silver = pd.concat([s1, s2], ignore_index=True)
    c = copy.deepcopy(cfg)
    c["data"]["league_meta"] = {"X1": {"country": "X", "tier": 1}, "X2": {"country": "X", "tier": 2}}
    g = build_gold(silver, c)
    promoted = g[(g["season"] == "2122") & (g["home_team"] == "Team0_b")]
    assert (promoted["home_tier_move"] == 1).all()
    stayed = g[(g["season"] == "2122") & (g["home_team"] == "Team1")]
    assert (stayed["home_tier_move"] == 0).all()
    assert g[g["season"] == "2021"]["home_tier_move"].isna().all()


def test_pi_ratings_update_and_symmetry():
    from features.pi_ratings import PiRatings
    pi = PiRatings()
    assert pi.expected_gd("L", "A", "B") == 0
    pi.update("L", "A", "B", 3, 0)
    rh, ra = pi.ratings("L", "A")
    assert rh > 0 and np.isclose(ra, 0.7 * rh)                 # transfert gamma vers la note extérieur
    bh, ba = pi.ratings("L", "B")
    assert ba < 0 and np.isclose(bh, 0.7 * ba)
    assert pi.expected_gd("L", "A", "B") > 0


def test_season_stakes_dead_rubber_and_threat():
    from features.season_stakes import SeasonStakes
    st = SeasonStakes({}, default_spots=1)
    teams = ["A", "B", "C", "D"]                               # 4 équipes -> 6 matchs chacune
    for t in teams:
        st.register("L", "2021", t)
    for _ in range(5):                                         # A bat B, C bat D (5 fois)
        st.update("L", "2021", "A", "B", 1, 0)
        st.update("L", "2021", "C", "D", 1, 0)
    a = st.features("L", "2021", "A", "a")
    d = st.features("L", "2021", "D", "d")
    assert a["a_games_left"] == 1 and a["a_gap_top"] == 0 and a["a_title_alive"] == 1
    assert d["d_releg_threat"] == 1
    assert st.features("L", "2021", "B", "b")["b_title_alive"] == 0   # 15 points de retard, 1 match


def test_joint_probabilities_from_score_matrix():
    from models.poisson.dixon_coles import derived_markets, outcome_probs
    rng = np.random.default_rng(0)
    m = rng.random((11, 11)); m /= m.sum()
    d = derived_markets(m)
    ph, pdr, pa = outcome_probs(m)
    assert d["p_H_over25"] <= ph and d["p_D_over25"] <= pdr and d["p_A_over25"] <= pa
    assert np.isclose(d["p_H_over25"] + d["p_D_over25"] + d["p_A_over25"], d["p_over25"])


def test_consensus_filter_one_ticket_per_match_and_unanimity():
    import pandas as pd
    from evaluation.consensus_filter import tickets
    row = {"match_id": "m1", "kickoff_utc": pd.Timestamp("2024-01-01", tz="UTC"), "league": "E0",
           "season": "2324", "y": 0, "uncertainty_disagreement": 0.01}
    for o, odd in zip("HDA", (2.5, 3.4, 3.0)):
        row[f"odds_pre_avg_{o}"] = odd
        row[f"odds_close_{o}"] = odd
    probs = {"H": 0.5, "D": 0.35, "A": 0.15}          # valeur sur H et D pour tous les modèles
    for m in ("elo_logit", "dixon_coles", "logreg", "lgbm", "ensemble_cal"):
        for o in "HDA":
            row[f"p_{m}_{o}"] = probs[o]
    df = pd.DataFrame([row, {**row, "match_id": "m2", "p_lgbm_H": 0.30, "p_lgbm_D": 0.25}])
    t = tickets(df, edge=0.0, dis_max=1.0, odds_max=100)
    assert list(t["match_id"]) == ["m1"]               # m2 : pas d'unanimité -> aucun ticket
    assert t.iloc[0]["outcome"] == "H"                 # une seule issue : la plus grande valeur (0.25 > 0.19)
