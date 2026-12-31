import numpy as np
import pandas as pd
import pytest

from agents import keno as K


@pytest.mark.parametrize("n,one_in,top_in", [(10, 7.78, 4_446_435), (9, 3.87, 662_235), (8, 11.20, 110_373), (7, 10.68, 20_273),
                                             (6, 20.26, 4_055), (5, 7.43, 875), (4, 15.16, 202)])
def test_probabilities_match_official_table(n, one_in, top_in):
    assert 1 / K.value(n)["p_any"] == pytest.approx(one_in, abs=0.006)
    assert 1 / K.prob(n, n) == pytest.approx(top_in, abs=0.6)


def test_multiplier_raises_return_but_never_to_break_even():
    assert sum(K.MULT.values()) == pytest.approx(1)
    for n in K.TABLE:
        a, b = K.value(n), K.value(n, multiplier=True)
        assert b["cost"] == 2 * a["cost"]
        assert b["return"] == pytest.approx(a["return"] * 2.45 / 2)
        assert a["return"] < b["return"] < 1


def test_four_numbers_return_by_hand():
    assert K.value(4)["return"] == pytest.approx(70 * K.prob(4, 4) + 3 * K.prob(4, 3))


def test_ticket_payout():
    draw = list(range(1, 17))
    assert K.payout([1, 2, 3, 4], draw) == 70
    assert K.payout([1, 2, 3, 50], draw, stake=5, coef=3) == 45
    assert K.payout(list(range(40, 50)), draw) == 2          # 10 cochés, aucun trouvé
    assert K.payout([1, 2, 50, 51], draw) == 0


def test_simulation_is_consistent_with_theory():
    s = K.simulate(4, 30, seed=0)
    assert s["mean"] == pytest.approx(30 * (K.value(4)["return"] - 1), abs=0.6)
    assert 0.5 < s["p_loss"] < 1


def test_backtest_on_random_draws_finds_the_theoretical_return():
    rng = np.random.default_rng(0)
    draws = np.array([rng.choice(56, 16, replace=False) + 1 for _ in range(400)])
    assert K.backtest(draws, 5, grids=20_000) == pytest.approx(K.value(5)["return"], abs=0.03)


def test_rule_date_detects_a_newer_rule():
    html = '"title":"Règlement Keno","subTitle":"À partir du {}","href":"https://x/{}.pdf"'
    assert K.rule_is_current(html.format("30/03/2026", "a"), "Keno", K.RULE_DATE)
    assert not K.rule_is_current(html.format("01/02/2027", "b"), "Keno", K.RULE_DATE)
    assert K.rule_is_current("page illisible", "Keno", K.RULE_DATE) is None
