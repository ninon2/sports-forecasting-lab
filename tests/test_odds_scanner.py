from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from agents.odds_scanner import closing_value, detect_signals, fair_probs, match_results, quotes_from_events, verdict


def event(eid, books, home="Arsenal", away="Chelsea", t="2026-11-21T15:00:00Z"):
    return {"id": eid, "sport_key": "soccer_epl", "commence_time": t, "home_team": home, "away_team": away,
            "bookmakers": [{"key": k, "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": o[0]}, {"name": "Draw", "price": o[1]}, {"name": away, "price": o[2]}]}]}
                for k, o in books.items()]}


def test_fair_probs_remove_margin():
    p = fair_probs(np.array([1.9, 3.6, 4.2]))
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx((1 / 1.9) / (1 / 1.9 + 1 / 3.6 + 1 / 4.2))


def test_signal_requires_value_and_pinnacle():
    now = datetime(2026, 11, 20, 8, tzinfo=timezone.utc)
    ev = [event("e1", {"pinnacle": (2.0, 3.6, 4.0), "winamax_fr": (2.20, 3.3, 3.6), "betclic_fr": (2.05, 3.4, 3.7)}),
          event("e2", {"winamax_fr": (3.0, 3.0, 3.0)}),                                   # pas de Pinnacle
          event("e3", {"pinnacle": (2.0, 3.6, 4.0), "betclic_fr": (1.95, 3.4, 3.8)})]       # aucune valeur
    q = quotes_from_events(ev, now, "signal")
    s = detect_signals(q)
    assert list(s["event_id"]) == ["e1"]
    r = s.iloc[0]
    assert (r["outcome"], r["bookmaker"], r["odds"]) == ("H", "winamax_fr", 2.20)
    assert r["value"] == pytest.approx(fair_probs(np.array([2.0, 3.6, 4.0]))[0] * 2.20 - 1)


def test_closing_value_uses_last_close_snapshot_before_kickoff():
    t0 = datetime(2026, 11, 20, 8, tzinfo=timezone.utc)
    t1 = datetime(2026, 11, 21, 14, 52, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 21, 15, 30, tzinfo=timezone.utc)                                  # après le coup d'envoi
    q = pd.concat([quotes_from_events([event("e1", {"pinnacle": (2.0, 3.6, 4.0), "winamax_fr": (2.2, 3.3, 3.6)})], t0, "signal"),
                   quotes_from_events([event("e1", {"pinnacle": (1.8, 3.8, 4.6)})], t1, "close"),
                   quotes_from_events([event("e1", {"pinnacle": (5.0, 3.0, 1.5)})], t2, "close")])
    s = closing_value(detect_signals(q[q["kind"] == "signal"]), q)
    assert s.iloc[0]["clv"] == pytest.approx(2.2 * fair_probs(np.array([1.8, 3.8, 4.6]))[0] - 1)


def test_verdict_needs_sample_and_positive_ci():
    rng = np.random.default_rng(0)
    assert verdict(pd.DataFrame({"clv": rng.normal(0.05, 0.02, 40)}))["code"] == "insufficient"
    assert verdict(pd.DataFrame({"clv": rng.normal(0.05, 0.02, 200)}))["code"] == "real_gap"
    assert verdict(pd.DataFrame({"clv": rng.normal(0.0, 0.05, 200)}))["code"] == "no_gap"


def test_match_results_fuzzy_names_same_day():
    sig = pd.DataFrame([{"sport": "soccer_epl", "commence_time": "2026-11-21T15:00:00Z",
                         "home_team": "Manchester United", "away_team": "Tottenham Hotspur"}])
    hist = pd.DataFrame([
        {"league": "E0", "kickoff_utc": pd.Timestamp("2026-11-21T15:00Z"), "home_team": "Man United", "away_team": "Tottenham", "result": "A"},
        {"league": "E0", "kickoff_utc": pd.Timestamp("2026-11-21T15:00Z"), "home_team": "Everton", "away_team": "Fulham", "result": "H"}])
    assert match_results(sig, hist).iloc[0] == "A"


def test_tick_schedules_one_signal_per_day_and_one_close_per_slot(tmp_path, monkeypatch):
    import agents.odds_scanner as sc
    for name, val in {"OUT_DIR": tmp_path, "STATE": tmp_path / "state.json", "QUOTES": tmp_path / "q.parquet",
                      "SIGNALS": tmp_path / "s.parquet", "LEAGUES": {"soccer_epl": "E0"}}.items():
        monkeypatch.setattr(sc, name, val)
    kick = "2026-11-21T15:00:00Z"
    monkeypatch.setattr(sc, "api", lambda path, **k: ([{"commence_time": kick}], {}))
    calls = []

    def fake_fetch(sport, kind, now):
        calls.append(kind)
        return [event("e1", {"pinnacle": (2.0, 3.6, 4.0), "winamax_fr": (2.2, 3.3, 3.6)}, t=kick)], \
            {"x-requests-remaining": "400"}
    monkeypatch.setattr(sc, "fetch_odds", fake_fetch)
    log = lambda *_: None
    sc.tick(datetime(2026, 11, 20, 7, 0, tzinfo=timezone.utc), log)    # avant 8h : rien
    sc.tick(datetime(2026, 11, 20, 8, 5, tzinfo=timezone.utc), log)    # signal
    sc.tick(datetime(2026, 11, 20, 8, 15, tzinfo=timezone.utc), log)   # déjà fait aujourd'hui
    sc.tick(datetime(2026, 11, 21, 14, 50, tzinfo=timezone.utc), log)  # signal du jour + clôture
    sc.tick(datetime(2026, 11, 21, 14, 55, tzinfo=timezone.utc), log)  # clôture déjà faite
    assert calls == ["signal", "signal", "close"]
    s = pd.read_parquet(tmp_path / "s.parquet")
    assert len(s) == 1                                                  # un seul signal par match


def test_report_without_signals_is_not_a_failure(tmp_path, monkeypatch):
    """La tâche quotidienne ne doit pas tomber en échec tant qu'aucun signal n'existe."""
    import agents.odds_scanner as sc
    monkeypatch.setattr(sc, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sc, "SIGNALS", tmp_path / "signals.parquet")
    assert sc.main(["report"]) == 0
    assert "aucun signal" in (tmp_path / "suivi.md").read_text()
