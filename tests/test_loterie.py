import numpy as np
import pandas as pd
import pytest

from agents import loterie as L


@pytest.mark.parametrize("game,one_in,jackpot", [
    ("loto", 5.99, 19_068_840), ("eurodreams", 4.66, 19_191_900), ("crescendo", 3.92, 3_268_760),
    ("euromillions", 12.98, 139_838_160)])
def test_probabilities_match_official_rules(game, one_in, jackpot):
    p = L.rank_probs(game)
    assert 1 / p.sum() == pytest.approx(one_in, abs=0.01)
    assert 1 / p[0] == pytest.approx(jackpot)


@pytest.mark.parametrize("game,main,extra,rank", [
    ("loto", [1, 2, 3, 4, 5], [7], 1), ("loto", [1, 2, 3, 4, 40], [8], 4), ("loto", [40, 41, 42, 43, 44], [7], 9),
    ("loto", [1, 41, 42, 43, 44], [8], None)])
def test_rank_of_ticket(game, main, extra, rank):
    assert L.rank_of(game, main, extra, [1, 2, 3, 4, 5], [7]) == rank


def crescendo(winners_by_hour, date="02/01/2027"):
    return pd.DataFrame([{"dt": pd.Timestamp(f"2027-01-02 {13 + i}:00"), "w1": w} for i, w in enumerate(winners_by_hour)])


def test_crescendo_jackpot_accumulates_and_resets():
    assert L.crescendo_jackpots(crescendo([0] * 7)).tolist() == [i * 100_000 for i in range(1, 8)]
    assert L.crescendo_jackpots(crescendo([0, 1, 0])).tolist() == [100_000, 200_000, 100_000]


def test_crescendo_value_depends_on_jackpot_and_sales():
    high, low = L.crescendo_value(700_000, 900_000), L.crescendo_value(100_000, 900_000)
    assert high["ev"] == pytest.approx(1.25, abs=0.02) and high["play"]
    assert low["ev"] < 0.7 and not low["play"]
    assert not L.crescendo_value(700_000, 2_000_000)["play"]
    assert high["ev_without_jackpot"] < high["ev"]


def test_share_of_jackpot_decreases_with_sales():
    assert L.share_factor(0, 1e-6) == pytest.approx(1.0)
    assert L.share_factor(5e6, 1e-7) < 1


def test_grids_are_valid_and_less_popular():
    w = np.zeros(49)
    w[:31] = 0.05
    grids = L.make_grids("loto", 5, w, seed=1)
    assert len({tuple(g["main"]) for g in grids}) == 5
    for g in grids:
        assert len(set(g["main"])) == 5 and all(1 <= x <= 49 for x in g["main"]) and 1 <= g["extra"][0] <= 10
    assert np.mean([sum(x > 31 for x in g["main"]) for g in grids]) > 5 * 18 / 49


def test_popularity_recovers_overplayed_number():
    rng = np.random.default_rng(0)
    draws = np.array([rng.choice(49, 5, replace=False) + 1 for _ in range(600)])
    y = 0.2 * (draws == 7).any(axis=1) + rng.normal(0, 0.02, 600)
    w, corr = L.fit_popularity(draws, y, 49)
    assert w.argmax() == 6 and corr > 0.7


def test_simulation_reports_losing_probability():
    s = L.simulate_crescendo(700_000, 900_000, 10, seed=0)
    assert 0.6 < s["p_loss"] < 0.9 and s["median"] < 0
    # davantage de grilles vendues : plus de risque qu'un autre gagne, et moins à partager
    assert L.simulate_crescendo(700_000, 3_000_000, 10, seed=0)["p_loss"] > s["p_loss"]


def test_invalid_download_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        L.save_archive(b"<html>maintenance</html>", tmp_path / "loto.csv")
    assert not (tmp_path / "loto.csv").exists()
