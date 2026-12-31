import numpy as np
import pandas as pd
import pytest

from agents.picks import confidence_table, rank_picks, render


def history():
    """10 favoris à 85 % (8 gagnants, cote 1.10) et 10 favoris à 45 % (4 gagnants, cote 2.0)."""
    rows = [{"p": (0.85, 0.10, 0.05), "o": 1.10, "result": "H" if k < 8 else "D"} for k in range(10)]
    rows += [{"p": (0.45, 0.30, 0.25), "o": 2.0, "result": "H" if k < 4 else "A"} for k in range(10)]
    return pd.DataFrame([{**{f"p_blend_market_{x}": r["p"][i] for i, x in enumerate("HDA")},
                          **{f"odds_pre_avg_{x}": r["o"] for x in "HDA"}, "result": r["result"]} for r in rows])


def upcoming():
    base = {"league": "E0", "kickoff_utc": pd.Timestamp("2027-01-02T15:00Z"), "odds_pre_avg_H": 1.5,
            "odds_pre_avg_D": 4.0, "odds_pre_avg_A": 6.0}
    def row(home, p, **kw):
        return {**base, "home_team": home, "away_team": "X", **dict(zip([f"p_blend_market_{x}" for x in "HDA"], p)), **kw}
    return pd.DataFrame([row("Serré", (0.40, 0.30, 0.30)), row("Net", (0.05, 0.10, 0.85)),
                         row("Passé", (0.9, 0.05, 0.05), kickoff_utc=pd.Timestamp("2026-01-01T15:00Z")),
                         row("Sans proba", (np.nan, np.nan, np.nan))])


def test_confidence_table_reports_hit_rate_and_loss():
    t = confidence_table(history()).set_index("low")
    assert t.loc[0.8, "n"] == 10 and t.loc[0.8, "hit_rate"] == pytest.approx(0.8)
    assert t.loc[0.8, "roi"] == pytest.approx(0.8 * 1.10 - 1)
    assert t.loc[0.0, "hit_rate"] == pytest.approx(0.4)


def test_rank_keeps_future_matches_sorted_by_probability():
    r = rank_picks(upcoming(), confidence_table(history()), now=pd.Timestamp("2026-12-30T00:00Z"))
    assert list(r["home_team"]) == ["Net", "Serré"]
    first = r.iloc[0]
    assert (first["pick"], first["p_pick"], first["odds"]) == ("2", pytest.approx(0.85), 6.0)
    assert first["hist_hit_rate"] == pytest.approx(0.8)
    assert (first["double_chance"], first["p_double"]) == ("X2", pytest.approx(0.95))


def test_render_warns_and_handles_empty():
    table = confidence_table(history())
    assert "Aucun match à venir" in render(rank_picks(upcoming().iloc[:0], table), table)
    md = render(rank_picks(upcoming(), table, now=pd.Timestamp("2026-12-30T00:00Z")), table)
    assert "Net – X" in md and "aucun avantage" in md.lower()
