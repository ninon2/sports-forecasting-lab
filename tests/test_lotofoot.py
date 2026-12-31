import itertools

import numpy as np
import pandas as pd
import pytest

from agents import lotofoot as F


def test_power_margin_removal():
    p = F.fair([1.5, 4.0, 7.0])
    assert p.sum() == pytest.approx(1)
    raw = 1 / np.array([1.5, 4.0, 7.0])
    assert p[0] > (raw / raw.sum())[0]          # corrige le biais favori / outsider


def test_column_value_matches_brute_force():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet([3, 2, 2], 7), rng.dirichlet([3, 2, 2], 7)
    pools, col = np.array([50_000.0, 60_000.0]), [0, 1, 2, 0, 0, 1, 2]
    stakes, want = 200_000, 0.0
    for r in itertools.product(range(3), repeat=7):
        k = sum(a != b for a, b in zip(r, col))
        if k > 1:
            continue
        hits = q[range(7), r]
        same = np.prod(hits)
        w = same if k == 0 else sum(np.prod(np.delete(hits, i)) * (1 - hits[i]) for i in range(7))
        want += np.prod(p[range(7), r]) * F.shared(pools[k], stakes * w)
    assert F.column_value(p, q, col, pools, stakes)["ev"] == pytest.approx(want, rel=1e-9)


def test_playing_like_the_crowd_returns_the_takeout():
    p = np.tile([0.5, 0.3, 0.2], (7, 1))
    pools = 0.7 * 1e7 * np.array([.45, .55])
    # Moyenne sur TOUTES les colonnes, pondérée par ce que joue le public : exactement 70 % des mises.
    cols = list(itertools.product(range(3), repeat=7))
    mean = sum(p[range(7), c].prod() * F.column_value(p, p, c, pools, 1e7)["ev"] for c in cols)
    assert mean == pytest.approx(0.70, abs=1e-3)


def test_prudent_value_never_exceeds_the_theoretical_one():
    p, q = np.tile([0.5, 0.27, 0.23], (7, 1)), np.tile([0.7, 0.15, 0.15], (7, 1))
    for b in F.robust_columns(p, q, F.pools(7, 2e5, 0), 2e5):
        assert b["ev_prudent"] <= b["ev"] + 1e-12
        assert b["ev_no_first"] < b["ev"]


def test_best_columns_prefer_neglected_outcomes():
    p, q = np.tile([0.5, 0.27, 0.23], (7, 1)), np.tile([0.7, 0.15, 0.15], (7, 1))
    pools = 0.7 * 3e5 * np.array([.45, .55])
    best = F.best_columns(p, q, pools, 3e5, count=3, min_p_win=0.0)
    assert len({tuple(b["col"]) for b in best}) == 3
    assert best[0]["ev"] > F.column_value(p, q, [0] * 7, pools, 3e5)["ev"]
    strict = F.best_columns(p, q, pools, 3e5, count=1, min_p_win=0.9)[0]
    assert strict["p_win"] >= 0.9 * F.column_value(p, q, [0] * 7, pools, 3e5)["p_win"]


def test_pools_respect_guaranteed_jackpot():
    assert F.pools(15, 1e6, 2_500_000)[0] == 2_500_000
    assert F.pools(15, 1e6, 0)[0] == pytest.approx(0.7 * 0.4 * 1e6)


def test_archive_keeps_last_snapshot_before_close_and_settles(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "ARCHIVE", tmp_path / "a.parquet")
    row = {"key": "7-1", "close": "2027-01-02T10:00:00Z", "taken_at": "2027-01-01T10:00:00Z", "kind": "conseil",
           "col": "1N2", "ev": 1.2}
    F.archive([row]); F.archive([{**row, "taken_at": "2027-01-02T09:00:00Z", "col": "111"}])
    F.archive([{**row, "taken_at": "2027-01-02T11:00:00Z", "col": "222"}])      # après la clôture : ignoré
    last = F.final_tickets(pd.read_parquet(F.ARCHIVE))
    assert last["col"].tolist() == ["111"]
    assert F.settle("1N2", ["1", "N", "1"], [100.0, 7.5]) == 7.5
    assert F.settle("1N2", ["2", "1", "1"], [100.0, 7.5]) == 0.0


def test_fitted_crowd_keeps_published_shares_and_shares_favourites_more():
    q = np.tile([0.6, 0.25, 0.15], (7, 1))
    mix = sum(w * q[0] ** a / (q[0] ** a).sum() for w, a in F.CROWD)
    assert mix == pytest.approx(q[0], abs=0.02)
    pools = F.pools(7, 2e5, 0)
    fav = [0] * 7
    assert F.column_value(q, q, fav, pools, 2e5, F.CROWD)["ev"] < F.column_value(q, q, fav, pools, 2e5)["ev"]


def test_p_any_win_matches_exact_probability():
    p = np.tile([0.5, 0.3, 0.2], (7, 1))
    exact = 0.5 ** 7 + 7 * 0.5 ** 7
    assert F.p_any_win(p, [[0] * 7], 1) == pytest.approx(exact, abs=0.003)


def test_early_public_shares_are_rejected():
    p = np.tile([0.49, 0.26, 0.25], (8, 1))
    q = np.tile([0.58, 0.23, 0.19], (8, 1))
    assert F.shares_settled(p, q)
    q[1] = [0.99, 0.005, 0.005]                 # grille ouverte depuis peu, presque aucun joueur
    assert not F.shares_settled(p, q)
