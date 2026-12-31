"""Walk-forward, empilement, validation des sources, simulation et machine à états."""
import numpy as np
import pandas as pd
import pytest

from agents.orchestrator import InvalidTransition, Orchestrator, State
from core.schemas import Check, StageResult
from evaluation.leakage_checks import probability_invariants, walk_forward_checks
from evaluation.walk_forward import run_meta, run_walk_forward
from features.builder import build_gold
from ingestion.source_validation import validate_silver
from simulation.bankroll import run_bankroll
from simulation.multiples import build_multiples
from simulation.singles import evaluate_flat, select_singles


@pytest.fixture(scope="module")
def preds(silver, cfg):
    gold = build_gold(silver, cfg)
    p, _ = run_walk_forward(gold, cfg, models=["freq", "elo_logit", "dixon_coles", "logreg", "lgbm"],
                            log=lambda m: None)
    p, meta = run_meta(p, cfg)
    return p, meta


def test_walk_forward_is_out_of_sample(preds):
    p, meta = preds
    checks = walk_forward_checks(p, meta) + probability_invariants(p, ["dixon_coles", "blend_market"])
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]
    assert (p["season"] >= "2122").all()


def test_source_validation_catches_errors(silver, cfg):
    bad = silver.copy()
    bad.loc[0, "result"] = "A" if bad.loc[0, "result"] != "A" else "H"
    bad = pd.concat([bad, bad.iloc[[5]]])
    checks = {c.name: c for c in validate_silver(bad, cfg["data"])}
    assert not checks["result_consistent_with_score"].passed
    assert not checks["no_duplicates"].passed


def test_singles_one_bet_per_match_and_roi(preds):
    p, _ = preds
    bets = select_singles(p, "ensemble_cal", 0.0, 1.01, 50.0)
    assert bets["match_id"].is_unique
    ev = evaluate_flat(bets, 1.0, 100)
    expected = (np.where(bets["won"] == 1, bets["odds"] - 1, -1)).sum() / len(bets)
    assert np.isclose(ev["roi"], expected)


def test_multiples_never_combine_same_match():
    singles = pd.DataFrame({"match_id": ["m1", "m1"], "day": [1, 1], "ev": [0.1, 0.2], "p_model": [0.5, 0.3],
                            "p_market": [0.5, 0.3], "odds": [2.2, 3.5], "close_odds": [2.1, 3.4], "won": [1, 0],
                            "league": ["X", "X"], "kickoff_utc": pd.to_datetime(["2024-01-01"] * 2, utc=True)})
    with pytest.raises(AssertionError):
        build_multiples(singles, legs=2)


def test_bankroll_flat_accounting():
    t = pd.DataFrame({"day": [1, 1, 2], "p_model": [0.5, 0.5, 0.5], "odds": [2.5, 2.0, 3.0], "won": [1, 0, 0],
                      "kickoff_utc": pd.to_datetime(["2024-01-01"] * 3, utc=True)})
    r = run_bankroll(t, initial=100.0, staking="flat", flat_stake=10.0)
    assert np.isclose(r["final_bankroll"], 100 + 15 - 10 - 10)


def test_orchestrator_blocks_on_critical_failure(tmp_path, cfg):
    orch = Orchestrator(cfg, run_dir=tmp_path, log=lambda m: None)
    with pytest.raises(InvalidTransition):
        orch.advance(StageResult("DATA", checks=[Check("leak", False, "fuite")]))
    assert orch.state == State.FAILED


def test_orchestrator_advances_in_order(tmp_path, cfg):
    orch = Orchestrator(cfg, run_dir=tmp_path, log=lambda m: None)
    for expected in (State.DATA_VALIDATED, State.MODELED, State.CALIBRATED, State.AUDITED, State.REPORTED):
        orch.advance(StageResult("X", checks=[Check("ok", True)]))
        assert orch.state == expected
    with pytest.raises(InvalidTransition):
        orch.advance(StageResult("X"))


def test_budget_never_risks_more_than_budget_and_withdrawals_are_kept():
    from simulation.budget import simulate_budget
    bounds = [(0, 1), (1, 2), (2, 3)]
    r = simulate_budget(bounds, np.array([3.0, 2.0, 2.0]), np.array([1, 0, 0]), stake=10, risk_budget=200,
                        withdraw_share=0.5)
    # jour 1 : +20, on retire 10 ; jours 2-3 : -10 -10
    assert r["withdrawn"] == 10 and r["exposed_end"] == 200 + 20 - 10 - 20
    assert r["net_result"] == 0 and not r["exhausted"]
    lose = simulate_budget([(i, i + 1) for i in range(30)], np.full(30, 2.0), np.zeros(30), 10, 200, 0.5)
    assert lose["exhausted"] and lose["staked"] == 200 and lose["net_result"] == -200


def test_concentration_detects_single_big_win():
    from evaluation.diagnostics import concentration
    t = pd.DataFrame({"odds": [50.0] + [2.0] * 99, "won": [1] + [0] * 99})
    c = concentration(t, top_k=5)
    assert c["profit_total"] < 0 or c["depends_on_few_wins"]
    t2 = pd.DataFrame({"odds": [80.0] + [1.5] * 99, "won": [1] + [0] * 60 + [1] * 39})
    assert concentration(t2, top_k=1)["depends_on_few_wins"]


def test_multiples_three_and_four_legs():
    singles = pd.DataFrame({"match_id": [f"m{i}" for i in range(4)], "day": [1] * 4, "ev": [0.1, 0.2, 0.3, 0.4],
                            "p_model": [0.5] * 4, "p_market": [0.45] * 4, "odds": [2.0] * 4, "close_odds": [1.9] * 4,
                            "won": [1, 1, 1, 0], "league": ["X"] * 4,
                            "kickoff_utc": pd.to_datetime(["2024-01-01"] * 4, utc=True)})
    m3 = build_multiples(singles, legs=3, max_per_day=4)
    m4 = build_multiples(singles, legs=4, max_per_day=4)
    assert len(m3) == 4 and len(m4) == 1
    assert m4.iloc[0]["odds"] == 16.0 and m4.iloc[0]["won"] == 0 and m3["won"].sum() == 1
