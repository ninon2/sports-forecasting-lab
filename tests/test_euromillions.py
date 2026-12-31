import numpy as np
import pytest

from agents import euromillions as E
from agents import loterie as L


def test_etoile_plus_probabilities_match_every_official_rank():
    # Le règlement annonce aussi « environ 1 sur 4,8 » au total, mais ses propres rangs donnent 1 sur 4,7.
    official = [6_991_908.0, 621_502.9, 31_075.2, 14_125.1, 985.5, 706.3, 187.7, 114.5, 49.3, 5.7]
    assert 1 / E.etoile_probs() == pytest.approx(official, rel=0.005)


def test_joint_table_is_a_distribution_and_matches_ranks():
    J = E.joint_probs()
    assert J.sum() == pytest.approx(1)
    assert J[5, 2] == pytest.approx(L.rank_probs("euromillions")[0])


def test_simulation_with_option_wins_more_often_but_costs_more():
    main, star = np.full(13, 5.0), np.full(10, 2.0)
    a, b = E.simulate(1, main, star, False, seed=0), E.simulate(1, main, star, True, seed=0)
    assert b["cost"] == 3.5 and a["cost"] == 2.5
    assert b["p_nothing"] < a["p_nothing"]


def test_stars_are_drawn_among_the_least_played():
    w = np.array([1.0] * 6 + [0.0] * 6)
    for g in L.make_grids("euromillions", 20, np.zeros(50), seed=0, extra_weights=w):
        assert len(set(g["extra"])) == 2 and min(g["extra"]) > 6


def test_cost_of_multiple_grids():
    assert E.multiple_cost(5, 2) == 2.5
    assert E.multiple_cost(6, 3) == 2.5 * 6 * 3
