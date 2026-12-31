"""Simulation FICTIVE conforme au cadrage : 300 € de capital, dont 100 € préservés (jamais misés)
et 200 € de budget de risque ; règle de retrait d'une part de chaque bénéfice.

Règles :
- seules les sommes du « capital exposé » peuvent être misées ; on part de 200 € ;
- les 100 € préservés et les bénéfices retirés ne sont JAMAIS remis en jeu ;
- à la fin de chaque journée bénéficiaire, `withdraw_share` x bénéfice de la journée est retiré ;
- si le capital exposé ne permet plus de payer la mise, le budget est « épuisé » et on s'arrête.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.bankroll import day_bounds_of


def simulate_budget(day_bounds, odds: np.ndarray, won: np.ndarray, stake: float, risk_budget: float,
                    withdraw_share: float) -> dict:
    exposed, withdrawn = risk_budget, 0.0
    staked = gross_returns = lost = 0.0
    peak_net, max_dd = 0.0, 0.0
    exhausted_day = None
    n_bets = 0
    for d, (s, e) in enumerate(day_bounds):
        n = e - s
        if exposed < stake:
            exhausted_day = d
            break
        n_play = int(min(n, exposed // stake))          # on ne mise que ce qui est disponible
        o, w = odds[s:s + n_play], won[s:s + n_play]
        ret = float((w * o).sum() * stake)
        day_stake = stake * n_play
        staked += day_stake
        gross_returns += ret
        lost += stake * float((w == 0).sum())
        n_bets += n_play
        pnl = ret - day_stake
        exposed += pnl
        if pnl > 0 and withdraw_share > 0:
            take = withdraw_share * pnl
            exposed -= take
            withdrawn += take
        net = exposed + withdrawn - risk_budget
        peak_net = max(peak_net, net)
        max_dd = max(max_dd, peak_net - net)
    if exhausted_day is None and exposed < stake:
        exhausted_day = len(day_bounds)
    return {"stake": stake, "withdraw_share": withdraw_share, "n_bets": n_bets, "staked": staked,
            "gross_returns": gross_returns, "lost_stakes": lost, "withdrawn": withdrawn,
            "exposed_end": exposed, "net_result": exposed + withdrawn - risk_budget,
            "exhausted": exhausted_day is not None, "exhausted_day": exhausted_day,
            "max_drawdown_eur": max_dd}


def budget_report(tickets: pd.DataFrame, stakes: list[float], withdraw_shares: list[float], risk_budget: float,
                  n_paths: int, seed: int) -> pd.DataFrame:
    """Historique réel + Monte-Carlo (bootstrap des journées) pour chaque combinaison mise x retrait."""
    if tickets.empty:
        return pd.DataFrame()
    t = tickets.sort_values(["day", "kickoff_utc"]).reset_index(drop=True)
    odds, won = t["odds"].to_numpy(float), t["won"].to_numpy()
    bounds = day_bounds_of(t["day"].to_numpy())
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(bounds), size=len(bounds)) for _ in range(n_paths)]
    rows = []
    for stake in stakes:
        for ws in withdraw_shares:
            hist = simulate_budget(bounds, odds, won, stake, risk_budget, ws)
            nets, exh, days, wd = [], [], [], []
            for pick in picks:
                idx = np.concatenate([np.arange(*bounds[i]) for i in pick])
                lens = np.array([bounds[i][1] - bounds[i][0] for i in pick])
                ends = np.cumsum(lens)
                r = simulate_budget(list(zip(ends - lens, ends)), odds[idx], won[idx], stake, risk_budget, ws)
                nets.append(r["net_result"]); exh.append(r["exhausted"]); wd.append(r["withdrawn"])
                if r["exhausted"]:
                    days.append(r["exhausted_day"])
            nets = np.array(nets)
            rows.append({**{f"historique_{k}": v for k, v in hist.items() if k not in ("stake", "withdraw_share")},
                         "stake": stake, "withdraw_share": ws, "n_days": len(bounds),
                         "mc_prob_budget_exhausted": float(np.mean(exh)),
                         "mc_median_days_to_exhaustion": float(np.median(days)) if days else None,
                         "mc_net_p05": float(np.quantile(nets, 0.05)), "mc_net_median": float(np.median(nets)),
                         "mc_net_p95": float(np.quantile(nets, 0.95)), "mc_prob_net_loss": float((nets < 0).mean()),
                         "mc_withdrawn_median": float(np.median(wd))})
    return pd.DataFrame(rows)
