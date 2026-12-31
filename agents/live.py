"""Mode « live » : prévision des matchs à venir et suivi prospectif.

    python -m agents.live predict                          # matchs des 7 prochains jours (fixtures.csv)
    python -m agents.live predict --as-of 2026-11-06T09:00 # voyage dans le temps (vérification)
    python -m agents.live score                            # note les prévisions passées sur les vrais résultats

Garanties :
- l'instant de prévision est « maintenant » (ou --as-of) ; tout ce qui est publié après est exclu ;
- les modèles sont entraînés sur les résultats publiés avant cet instant ;
- ensemble, calibration et poids du marché sont ajustés sur des prévisions HORS ÉCHANTILLON
  (walk-forward sur la saison précédente et la saison en cours) ;
- chaque prévision est archivée dans un registre append-only (`reports/live/ledger.parquet`) :
  seul le suivi des prévisions `live` (pas `as_of`) constitue une preuve prospective.

Aucun pari n'est placé : il s'agit de probabilités de recherche.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import ROOT, code_hash, load_config, sha256_file, stable_hash
from core.schemas import Check, Severity
from evaluation.leakage_checks import timestamp_checks
from evaluation.probability_metrics import prob_matrix, summarize
from evaluation.robustness import paired_comparison
from evaluation.walk_forward import OUT, TABULAR, build_model
from features.builder import build_gold, feature_columns
from ingestion.historical_loader import read_raw_csv, to_bronze, to_silver
from ingestion.providers.football_data import FootballDataProvider, RawRecord, SOURCE_ID
from models.calibration.calibrators import fit_calibrator
from models.ensembles.ensemble import (apply_linear_pool, apply_market_blend, fit_linear_pool,
                                       fit_market_blend)
from models.poisson.dixon_coles import DixonColesModel

LIVE_DIR = ROOT / "reports" / "live"
LEDGER = LIVE_DIR / "ledger.parquet"
RESULT_COLS = ["home_goals", "away_goals", "home_sot", "away_sot", "home_shots", "away_shots", "home_xg", "away_xg"]


# ----------------------------------------------------------------------------- données
def _seasons(cfg: dict) -> list[str]:
    cur = cfg["live"]["current_season"]
    return sorted(set(cfg["data"]["seasons"]) | {cur})


def load_history(cfg: dict, offline: bool, log) -> pd.DataFrame:
    dcfg = cfg["data"]
    prov = FootballDataProvider(dcfg["base_url"])
    cur = cfg["live"]["current_season"]
    records = []
    for season in _seasons(cfg):
        for league in dcfg["leagues"]:
            if offline:
                rec = prov.latest(league, season)
                if rec is None:
                    raise FileNotFoundError(f"Pas de données locales pour {league} {season}")
            else:   # la saison en cours change chaque jour : toujours rafraîchie
                rec = prov.fetch(league, season, force=(season == cur))
            records.append(rec)
    log(f"[live] historique : {len(records)} fichiers (saison en cours {cur} rafraîchie : {not offline})")
    bronze = to_bronze(records, ROOT / "data" / "bronze" / "live_history.parquet")
    silver, _ = to_silver(bronze, dcfg, ROOT / "data" / "silver" / "live_history.parquet")
    return silver


def load_fixture_file(cfg: dict, offline: bool) -> tuple[pd.DataFrame, RawRecord | None]:
    prov = FootballDataProvider(cfg["data"]["base_url"])
    fx_dir = prov.raw_dir / "fixtures"
    if offline:
        files = sorted(fx_dir.glob("fixtures_*.csv"), key=lambda p: p.stat().st_mtime)
        if not files:
            return pd.DataFrame(), None
        path = files[-1]
        rec = RawRecord(SOURCE_ID, "ALL", "fixtures", cfg["live"]["fixtures_url"], str(path), sha256_file(path),
                        path.stat().st_size, datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
    else:
        import requests
        from ingestion.providers.football_data import USER_AGENT
        resp = requests.get(cfg["live"]["fixtures_url"], timeout=30, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        fx_dir.mkdir(parents=True, exist_ok=True)
        tmp = fx_dir / "fixtures.tmp"
        tmp.write_bytes(resp.content)
        digest = sha256_file(tmp)
        path = fx_dir / f"fixtures_{digest[:12]}.csv"
        tmp.replace(path)
        rec = RawRecord(SOURCE_ID, "ALL", "fixtures", cfg["live"]["fixtures_url"], str(path), digest,
                        len(resp.content), datetime.now(timezone.utc).isoformat())
        with open(prov.manifest, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.__dict__) + "\n")
    raw = read_raw_csv(rec.path)
    raw = raw[raw["Div"].isin(cfg["data"]["leagues"])].copy()
    if raw.empty:
        return pd.DataFrame(), rec
    bronze = raw.assign(league=raw["Div"], season=cfg["live"]["current_season"], source_id=rec.source_id,
                        raw_sha256=rec.sha256, ingested_at=rec.ingested_at, raw_row=np.arange(len(raw)))
    bronze = bronze.astype(str).replace({"nan": None})
    fx, _ = to_silver(bronze, cfg["data"], ROOT / "data" / "silver" / "live_fixtures_file.parquet")
    # Horodatage OBSERVÉ des cotes : l'instant où nous avons téléchargé le fichier.
    fx["odds_pre_published_at"] = pd.Timestamp(rec.ingested_at)
    fx.loc[fx["odds_pre_status"] != "missing", "odds_pre_status"] = "observed_timestamp"
    return fx, rec


def assemble(history: pd.DataFrame, fixture_file: pd.DataFrame, now: pd.Timestamp, horizon_days: int,
             as_of_mode: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historique connu à `now` + matchs à venir (résultats masqués, prévision imposée à `now`)."""
    end = now + pd.Timedelta(days=horizon_days)
    known = history[(history["result_published_at"] <= now) & (history["result_status"] == "observed")].copy()
    if as_of_mode:   # voyage dans le temps : les matchs de la fenêtre viennent de l'historique, résultats masqués
        fx = history[(history["kickoff_utc"] > now) & (history["kickoff_utc"] <= end)].copy()
        if fx.empty and len(fixture_file):
            fx = fixture_file[(fixture_file["kickoff_utc"] > now) & (fixture_file["kickoff_utc"] <= end)].copy()
    else:
        fx = fixture_file[(fixture_file["kickoff_utc"] > now) & (fixture_file["kickoff_utc"] <= end)].copy() \
            if len(fixture_file) else fixture_file
    if len(fx):
        fx = fx[~fx["match_id"].isin(known["match_id"])]
        fx[RESULT_COLS] = np.nan
        fx["result"] = None
        fx["result_status"] = "missing"
        for o in "HDA":                      # la clôture n'existe pas encore
            fx[f"odds_close_{o}"] = np.nan
        fx["odds_close_status"] = "not_yet_available"
        fx["forced_prediction_time"] = now
    known["forced_prediction_time"] = pd.NaT
    known["forced_prediction_time"] = known["forced_prediction_time"].dt.tz_localize("UTC")
    combined = pd.concat([known, fx], ignore_index=True) if len(fx) else known
    return combined, fx


# ----------------------------------------------------------------------------- modèles
def fit_meta(gold_hist: pd.DataFrame, cfg: dict, log) -> dict:
    """Walk-forward sur la (les) saison(s) récente(s) pour obtenir des prévisions hors échantillon,
    puis ajustement des poids d'ensemble, du calibrateur et du poids du marché sur celles-ci."""
    from evaluation.walk_forward import run_walk_forward
    seasons = sorted(gold_hist["season"].unique())
    cur = cfg["live"]["current_season"]
    back = cfg["live"]["meta_seasons_back"]
    idx = seasons.index(cur) if cur in seasons else len(seasons)
    first = seasons[max(0, idx - back)]
    mcfg = copy.deepcopy(cfg)
    mcfg["evaluation"]["first_test_season"] = first
    members = cfg["models"]["ensemble_members"]
    log(f"[live] prévisions hors échantillon depuis {first} pour ajuster ensemble/calibration")
    oos, _ = run_walk_forward(gold_hist, mcfg, members, log=lambda m: None)
    stack = np.stack([oos[[f"p_{m}_{o}" for o in OUT]].to_numpy() for m in members])
    y = oos["y"].to_numpy().astype(int)
    w = fit_linear_pool(stack, y)
    p_ens = apply_linear_pool(stack, w)
    calib = fit_calibrator(p_ens, y, cfg["models"]["calibration"])
    p_mkt = oos[[f"p_market_open_{o}" for o in OUT]].to_numpy()
    w_mkt = fit_market_blend(calib.transform(p_ens), p_mkt, y)
    return {"members": members, "weights": w, "calibrator": calib, "market_weight": w_mkt,
            "n_oos": int(len(oos)), "first_oos_season": first}


def predict(cfg: dict, now: pd.Timestamp, as_of_mode: bool, offline: bool, log=print) -> Path | None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = LIVE_DIR / f"{stamp}_{'asof' if as_of_mode else 'live'}"
    history = load_history(cfg, offline, log)
    fixture_file, fx_rec = (pd.DataFrame(), None) if as_of_mode and offline else load_fixture_file(cfg, offline)
    if not as_of_mode:
        # La prévision est produite APRÈS la collecte : sinon les cotes tout juste téléchargées seraient
        # jugées « publiées après l'instant de prévision » et rejetées à tort.
        now = pd.Timestamp.now(tz="UTC")
    combined, fx = assemble(history, fixture_file, now, cfg["live"]["horizon_days"], as_of_mode)
    checks: list[Check] = []
    if fx.empty:
        log(f"[live] aucun match à venir dans les {cfg['live']['horizon_days']} jours après {now:%Y-%m-%d %H:%M} UTC "
            f"(trêve internationale ? fichier fixtures non mis à jour ?). Rien à prévoir.")
        return None
    last_result = combined.loc[combined["result_status"] == "observed"].groupby("league")["result_published_at"].max()
    for lg, t in last_result.items():
        days = (now - t).days
        checks.append(Check(f"freshness_{lg}", days <= cfg["live"]["max_days_since_last_result"],
                            f"dernier résultat il y a {days} j", Severity.WARNING, value=days))

    gold = build_gold(combined, cfg)
    is_fx = gold["match_id"].isin(fx["match_id"])
    feats = feature_columns(cfg)
    checks += timestamp_checks(gold, feats)
    late = (gold.loc[is_fx, "feature_info_cutoff"] > now).sum()
    checks.append(Check("fixture_features_known_at_now", late == 0, f"{late} matchs", value=int(late)))
    no_hist = (~gold.loc[is_fx, "has_min_history"]).sum()
    checks.append(Check("fixture_teams_with_history", True, f"{no_hist} matchs avec une équipe sans historique "
                                                             f"suffisant (prévision moins fiable)", Severity.INFO))
    critical = [c for c in checks if c.severity == Severity.CRITICAL and not c.passed]
    if critical:
        log(f"[live] ARRÊT : contrôles critiques en échec {[c.name for c in critical]}")
        return None

    hist = gold[~is_fx]
    train = hist[(hist["result_status"] == "observed") & (hist["result_published_at"] <= now)]
    meta = fit_meta(hist, cfg, log)
    test = gold[is_fx]
    res = test[["match_id", "league", "season", "home_team", "away_team", "kickoff_utc", "prediction_time",
                "has_min_history", "mkt_status", "mkt_p_over25", "odds_pre_avg_H", "odds_pre_avg_D", "odds_pre_avg_A",
                "home_elo", "away_elo"]].copy()
    stack = []
    for name in cfg["models"]["base"]:
        if name == "dixon_coles":
            m = DixonColesModel(**cfg["models"]["dixon_coles"]).fit(train, ref_time=now)
            p, extra = m.predict_full(test)
            ex = pd.DataFrame(extra, index=test.index)
            for col in ex.columns:
                res[f"dc_{col}"] = ex[col]
        else:
            m = build_model(name, cfg, feats)
            m.fit(train[train["has_min_history"]] if name in TABULAR else train)
            p = m.predict_proba(test)
            if name == "logreg":
                res["logreg_explanation"] = m.explain(test)
        for k, o in enumerate(OUT):
            res[f"p_{name}_{o}"] = p[:, k]
    for k, o in enumerate(OUT):
        res[f"p_market_open_{o}"] = test[f"mkt_p_{o}"]
    stack = np.stack([res[[f"p_{m}_{o}" for o in OUT]].to_numpy() for m in meta["members"]])
    ens = apply_linear_pool(stack, meta["weights"])
    cal = meta["calibrator"].transform(ens)
    blend = apply_market_blend(cal, res[[f"p_market_open_{o}" for o in OUT]].to_numpy(), meta["market_weight"])
    for name, arr in (("ensemble", ens), ("ensemble_cal", cal), ("blend_market", blend)):
        for k, o in enumerate(OUT):
            res[f"p_{name}_{o}"] = arr[:, k]
    res["uncertainty_disagreement"] = stack.std(axis=0).mean(axis=1)
    B = cfg["live"].get("bootstrap_samples", 0)
    if B:
        log(f"[live] incertitude : bootstrap par semaines ({B} réentraînements de la régression logistique)")
        lo, hi = bootstrap_interval(train[train["has_min_history"]], test, cfg, feats, B, level=0.8)
        for k, o in enumerate(OUT):
            res[f"ci80_logreg_{o}_low"], res[f"ci80_logreg_{o}_high"] = lo[:, k], hi[:, k]
    res["model_minus_market_H"] = res["p_ensemble_cal_H"] - res["p_market_open_H"]
    res["mode"] = "as_of" if as_of_mode else "live"
    res["run_id"] = out_dir.name
    res = res.sort_values(["kickoff_utc", "league"])

    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out_dir / "predictions.parquet", index=False)
    manifest = {"run_id": out_dir.name, "mode": res["mode"].iloc[0], "prediction_time": now.isoformat(),
                "created_at": datetime.now(timezone.utc).isoformat(), "config_hash": stable_hash(cfg),
                "code_hash": code_hash(), "n_fixtures": len(res), "n_train": len(train),
                "fixtures_file": fx_rec.__dict__ if fx_rec else None,
                "meta": {"weights": dict(zip(meta["members"], np.round(meta["weights"], 4).tolist())),
                         "calibration": meta["calibrator"].name, "market_weight": round(meta["market_weight"], 4),
                         "n_oos": meta["n_oos"], "first_oos_season": meta["first_oos_season"]},
                "checks": [c.to_dict() for c in checks]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    (out_dir / "predictions.md").write_text(render_markdown(res, manifest), encoding="utf-8")
    ledger = pd.concat([pd.read_parquet(LEDGER), res]) if LEDGER.exists() else res
    ledger.drop_duplicates(["match_id", "run_id"]).to_parquet(LEDGER, index=False)
    (LIVE_DIR / "latest.txt").write_text(str(out_dir))
    log(f"[live] {len(res)} matchs prévus à {now:%Y-%m-%d %H:%M} UTC → {out_dir / 'predictions.md'}")
    return out_dir


def bootstrap_interval(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, feats: list[str], B: int,
                       level: float = 0.8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Incertitude d'estimation : la régression logistique est réentraînée B fois sur des semaines
    tirées avec remise (dépendance intra-semaine respectée) ; on renvoie les quantiles par issue."""
    rng = np.random.default_rng(seed)
    weeks = train["kickoff_utc"].dt.tz_localize(None).dt.to_period("W").astype(str).to_numpy()
    uniq = np.unique(weeks)
    groups = {w: np.flatnonzero(weeks == w) for w in uniq}
    draws = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[w] for w in pick])
        m = build_model("logreg", cfg, feats).fit(train.iloc[idx])
        draws.append(m.predict_proba(test))
    draws = np.stack(draws)
    a = (1 - level) / 2
    return np.quantile(draws, a, axis=0), np.quantile(draws, 1 - a, axis=0)


def render_markdown(res: pd.DataFrame, manifest: dict) -> str:
    lines = [f"# Prévisions — {manifest['run_id']}\n",
             f"Instant de prévision : {manifest['prediction_time']} (mode `{manifest['mode']}`). "
             f"Poids du marché dans le modèle principal : {manifest['meta']['market_weight']}.\n",
             "> Probabilités de recherche. L'audit historique n'a démontré **aucun avantage** sur le marché : "
             "ces chiffres ne sont pas des conseils de pari.\n",
             "| Coup d'envoi (UTC) | Match | Modèle principal 1/N/2 | Marché 1/N/2 | Ensemble sans marché 1/N/2 | "
             "P(domicile) logistique [IC 80 %] | Désaccord modèles | Scores probables |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda r, m: " / ".join(f"{r[f'p_{m}_{o}']:.0%}" if r[f"p_{m}_{o}"] == r[f"p_{m}_{o}"] else "n/d"  # noqa
                                for o in OUT)
    ci = lambda r: (f"{r['p_logreg_H']:.0%} [{r['ci80_logreg_H_low']:.0%}–{r['ci80_logreg_H_high']:.0%}]"  # noqa: E731
                    if "ci80_logreg_H_low" in r else "n/d")
    for _, r in res.iterrows():
        lines.append(f"| {r['kickoff_utc']:%a %d/%m %H:%M} | {r['league']} {r['home_team']} – {r['away_team']} | "
                     f"{f(r, 'blend_market')} | {f(r, 'market_open')} | {f(r, 'ensemble_cal')} | "
                     f"{ci(r)} | {r['uncertainty_disagreement']:.3f} | {r.get('dc_top_scores', '')} |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- suivi prospectif

# Règle de décision prospective, déclarée AVANT d'observer les résultats (cf. docs/CAHIER_DES_CHARGES_AGENTS.md).
def prospective_verdict(cmp_blend: dict | None, cmp_ens: dict | None, n: int, min_n: int = 300) -> dict:
    """Différences de log loss (modèle - marché), négatif = mieux que le marché.

    - ALERTE dès que le modèle principal est significativement MOINS bon que le marché (quel que soit n) ;
    - en dessous de `min_n` matchs avec cote : aucune conclusion favorable possible ;
    - au-delà : « avantage candidat » seulement si l'IC à 95 % du modèle principal est entièrement < 0.
    """
    d = (cmp_blend or {}).get("delta_log_loss")
    if d is None:
        return {"code": "insufficient", "label": f"échantillon insuffisant ({n}/{min_n} matchs avec cote)"}
    ci = f"{d['mean']:+.4f} [{d['ci_low']:+.4f} ; {d['ci_high']:+.4f}]"
    if d["ci_low"] > 0:
        return {"code": "alert", "label": f"ALERTE : modèle principal moins bon que le marché ({ci})"}
    if n < min_n:
        return {"code": "insufficient", "label": f"échantillon insuffisant ({n}/{min_n} matchs avec cote) — "
                                                 f"écart actuel {ci}"}
    if d["ci_high"] < 0:
        return {"code": "candidate", "label": f"avantage prospectif candidat ({ci}) — à confirmer par l'audit "
                                              "(CLV, rentabilité sous hypothèse nulle)"}
    return {"code": "no_edge", "label": f"aucun avantage démontré sur {n} matchs ({ci})"}


def weekly_curve(df: pd.DataFrame) -> list[dict]:
    """Écart cumulé de log loss avec le marché, semaine par semaine (modèle principal et ensemble)."""
    if df.empty:
        return []
    y = df["y"].to_numpy().astype(int)
    pm = prob_matrix(df, "market_open")
    rows = pd.DataFrame({"week": df["kickoff_utc"].dt.tz_localize(None).dt.to_period("W").astype(str).to_numpy()})
    ll_m = -np.log(np.clip(pm[np.arange(len(y)), y], 1e-15, 1))
    for m in ("blend_market", "ensemble_cal"):
        p = prob_matrix(df, m)
        rows[m] = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)) - ll_m
    agg = rows.groupby("week").agg(n=("blend_market", "size"), blend=("blend_market", "sum"),
                                   ens=("ensemble_cal", "sum")).sort_index()
    n_cum = agg["n"].cumsum()
    return [{"week": w, "n": int(r.n), "n_cum": int(n_cum[w]),
             "cum_delta_blend": float(agg["blend"].cumsum()[w] / n_cum[w]),
             "cum_delta_ensemble": float(agg["ens"].cumsum()[w] / n_cum[w])} for w, r in agg.iterrows()]


def render_tracking(card: dict) -> str:
    lines = ["# Suivi prospectif", "", f"Généré le {card['generated_at']} — {card['pending']} prévisions en attente "
             "de résultat.", "", "Seul le mode `live` est une preuve prospective. Règle déclarée à l'avance : "
             "≥ 300 matchs avec cote et IC à 95 % de l'écart (modèle principal − marché) entièrement négatif.", ""]
    for mode in ("live", "as_of"):
        if mode not in card:
            continue
        c = card[mode]
        lines += [f"## Mode `{mode}` — {c['n']} matchs ({c['n_with_market']} avec cote)", "",
                  f"**Statut : {c['status']['label']}**", "", "| Modèle | n | log loss | Brier | RPS |", "|---|---|---|---|---|"]
        lines += [f"| {m} | {t['n']} | {t['log_loss']:.4f} | {t['brier']:.4f} | {t['rps']:.4f} |"
                  for m, t in c["table"].items()]
        if c["weekly"]:
            lines += ["", "| Semaine | matchs | cumul | écart cumulé principal − marché | ensemble − marché |",
                      "|---|---|---|---|---|"]
            lines += [f"| {w['week']} | {w['n']} | {w['n_cum']} | {w['cum_delta_blend']:+.4f} | "
                      f"{w['cum_delta_ensemble']:+.4f} |" for w in c["weekly"]]
        lines.append("")
    return "\n".join(lines) + "\n"

def score(cfg: dict, offline: bool, log=print) -> dict | None:
    if not LEDGER.exists():
        log("[live] registre vide : lancer d'abord `predict`.")
        return None
    ledger = pd.read_parquet(LEDGER)
    history = load_history(cfg, offline, log)
    done = history[history["result_status"] == "observed"][["match_id", "result", "home_goals", "away_goals"]]
    # Une seule prévision par match et par mode : la plus récente émise avant le coup d'envoi.
    ledger = ledger[ledger["prediction_time"] < ledger["kickoff_utc"]].sort_values("prediction_time") \
        .drop_duplicates(["match_id", "mode"], keep="last")
    scored = ledger.merge(done, on="match_id", how="inner")
    scored["y"] = scored["result"].map({"H": 0, "D": 1, "A": 2})
    out = {"generated_at": datetime.now(timezone.utc).isoformat(), "pending": int(len(ledger) - len(scored))}
    models = ["blend_market", "ensemble_cal", "elo_logit", "dixon_coles", "market_open"]
    for mode, g in scored.groupby("mode"):
        table = {}
        for m in models:                       # chaque modèle sur les matchs où il a une prévision
            p = prob_matrix(g, m)
            ok = ~np.isnan(p).any(axis=1)
            if ok.any():
                table[m] = summarize(p[ok], g.loc[ok, "y"].to_numpy().astype(int))
        with_mkt = g[~g[[f"p_market_open_{o}" for o in OUT]].isna().any(axis=1)]
        cmp = paired_comparison(with_mkt, "ensemble_cal", "market_open", 1000) if len(with_mkt) >= 20 else None
        cmp_blend = paired_comparison(with_mkt, "blend_market", "market_open", 1000) if len(with_mkt) >= 20 else None
        min_n = int(cfg.get("audit", {}).get("min_matches_prospective", 300))
        out[mode] = {"n": int(len(g)), "n_with_market": int(len(with_mkt)), "table": table,
                     "ensemble_vs_market": cmp, "blend_vs_market": cmp_blend,
                     "status": prospective_verdict(cmp_blend, cmp, len(with_mkt), min_n),
                     "weekly": weekly_curve(with_mkt),
                     "note": "preuve prospective" if mode == "live" else "voyage dans le temps (vérification, "
                                                                          "pas une preuve prospective)"}
        summary = ", ".join(f"{m} {t['log_loss']:.4f} (n={t['n']})" for m, t in table.items())
        log(f"[live] {mode} : {len(g)} matchs notés — log loss : {summary}")
    if "live" in out:
        log(f"[live] statut prospectif : {out['live']['status']['label']}")
    (LIVE_DIR / "suivi.md").write_text(render_tracking(out))
    (LIVE_DIR / "scorecard.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    scored.to_parquet(LIVE_DIR / "scored.parquet", index=False)
    log(f"[live] {out['pending']} prévisions en attente de résultat")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prévisions des matchs à venir et suivi prospectif")
    ap.add_argument("command", choices=["predict", "score"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--as-of", help="instant de prévision simulé (ISO, UTC), pour vérification")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.command == "score":
        return 0 if score(cfg, a.offline) is not None else 1
    now = pd.Timestamp(a.as_of, tz="UTC") if a.as_of else pd.Timestamp.now(tz="UTC")
    predict(cfg, now, as_of_mode=bool(a.as_of), offline=a.offline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
