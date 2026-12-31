"""Page « Loteries » du tableau de bord : quand une grille vaut-elle son prix, et quels numéros sont peu joués ?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents import loterie as L  # noqa: E402

st.set_page_config(page_title="Loteries", layout="wide")
st.title("Loteries")
st.warning("Les tirages sont aléatoires : aucun numéro n'est plus probable qu'un autre. Cette page dit ce que vaut une "
           "grille et quels numéros sont peu joués, donc moins partagés. Ne jouez que ce que vous acceptez de perdre. "
           "Aide : Joueurs Info Service, 09 74 75 13 13.")

if st.sidebar.button("Actualiser les tirages (FDJ)"):
    with st.spinner("Téléchargement des archives officielles…"):
        bad = L.update(log=lambda *_: None)
    st.cache_data.clear()
    (st.sidebar.error if bad else st.sidebar.success)(f"Échec : {', '.join(bad)}" if bad else "Tirages à jour")
if not all((L.RAW / f"{g}.csv").exists() for g in L.ARCHIVES):
    st.info("Aucun tirage enregistré : cliquez sur « Actualiser les tirages » dans la barre latérale.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Calcul en cours…")
def get_summary() -> dict:
    return L.summary()


@st.cache_data(ttl=3600)
def get_draws(game: str) -> pd.DataFrame:
    return L.load(game)


S = get_summary()
C = S["crescendo"]
tabs = st.tabs(["Quand jouer", "Générer des grilles", "Vérifier une grille", "Preuves"])

with tabs[0]:
    st.subheader("Crescendo du samedi, 19 h")
    st.markdown("À 19 h, si personne n'a les 10 numéros, le jackpot est redistribué aux autres gagnants. "
                "Attendez le tirage de 18 h, puis relevez sur fdj.fr le jackpot mis en jeu à 19 h.")
    c1, c2, c3 = st.columns(3)
    jackpot = c1.select_slider("Jackpot annoncé pour 19 h (€)", options=list(range(100_000, 700_001, 100_000)), value=700_000)
    sales = c2.number_input("Grilles vendues attendues", 100_000, 5_000_000, int(round(C["n_pred"], -4)), 50_000,
                            help="Moyenne des 8 derniers samedis à 19 h")
    grids = c3.slider("Nombre de grilles à 1 €", 1, 50, 5)
    v, sim = L.crescendo_value(jackpot, sales), L.simulate_crescendo(jackpot, sales, grids, seed=0)
    m = st.columns(4)
    m[0].metric("Valeur moyenne par € misé", L.euros(v["ev"], 2))
    m[1].metric("Dont hors jackpot", L.euros(v["ev_without_jackpot"], 2), help="Ce que vit presque toujours un joueur")
    m[2].metric("Risque de perdre ce samedi", f"{sim['p_loss']:.0%}")
    m[3].metric("Résultat médian", L.euros(sim["median"], 2))
    if v["play"]:
        st.success("Tirage favorable en moyenne. Le résultat d'un samedi reste le plus souvent une perte : "
                   f"8 fois sur 10, il se situe entre {L.euros(sim['p10'], 2)} et {L.euros(sim['p90'], 2)}.")
    else:
        st.error("Tirage défavorable : une grille vaut en moyenne moins que son prix, ou trop peu au-dessus.")

    st.subheader("Loto, EuroMillions, EuroDreams")
    rows = []
    cols = st.columns(2)
    asked = {g: cols[i].number_input(f"Jackpot {L.GAMES[g]['label']} (M€)", 1.0, 300.0, S["games"][g]["jackpot"] / 1e6, 1.0,
                                     help="Prérempli ; à corriger si fdj.fr annonce autre chose")
             for i, g in enumerate(("loto", "euromillions"))}
    for g, s in S["games"].items():
        x = L.grid_value(g, get_draws(g), asked[g] * 1e6) if g in asked else s
        rows.append({"Jeu": L.GAMES[g]["label"], "Prix": L.euros(x["price"], 2), "Valeur moyenne": L.euros(x["ev"], 2),
                     "Retour": f"{x['return']:.0%}", "Favorable": "oui" if x["play"] else "non",
                     "Jackpot d'équilibre": L.euros(s["break_even"]) if s["break_even"] else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Jackpot d'équilibre : à partir de quand une grille vaut en moyenne son prix (approximatif au Loto, où peu de "
               "tirages ont atteint ce niveau). À l'EuroMillions, il dépasse le plafond actuel de 250 M€. "
               "Rentes EuroDreams comptées sans tenir compte de l'inflation.")

with tabs[1]:
    c1, c2 = st.columns(2)
    game = c1.selectbox("Jeu", list(L._RATIO), format_func=lambda g: L.GAMES[g]["label"])
    count = c2.slider("Nombre de grilles", 1, 20, 3)
    if st.button("Générer", type="primary"):
        name = {"loto": "N° Chance", "euromillions": "Étoiles", "eurodreams": "N° Dream", "crescendo": "Lettre"}[game]
        g = L.make_grids(game, count, np.array(S["pop"][game]["weights"]))
        st.dataframe(pd.DataFrame([{"Numéros": " - ".join(map(str, x["main"])),
                                    name: " - ".join(map(str, x["extra"])) or "attribuée par FDJ"} for x in g]),
                     hide_index=True, width="stretch")
        st.info("Ces grilles ont exactement les mêmes chances de gagner que n'importe quelle autre. Leur seul intérêt : "
                "en cas de gain, vous partagez en moyenne avec moins de monde.")

with tabs[2]:
    game = st.selectbox("Jeu ", list(L._RATIO), format_func=lambda g: L.GAMES[g]["label"])
    G, D = L.GAMES[game], get_draws(game)
    c1, c2, c3 = st.columns(3)
    order = D.index[::-1]
    k = c1.selectbox("Tirage", order, format_func=lambda i: f"{D['dt'][i]:%d/%m/%Y}" + (f" {D['dt'][i]:%Hh}" if game == "crescendo" else ""))
    main = c2.multiselect(f"Vos {G['n']} numéros", list(range(1, G["N"] + 1)), max_selections=G["n"])
    options = list("SAMEDI") if game == "crescendo" else list(range(1, G["M"] + 1))
    extra = c3.multiselect("Lettre" if game == "crescendo" else "Chance / étoiles / Dream", options, max_selections=G["m"])
    r = D.loc[k]
    st.write(f"Tirage : **{' - '.join(map(str, sorted(r['main'])))}** + **{' - '.join(map(str, r['extra']))}**")
    if len(main) == G["n"] and len(extra) == G["m"]:
        rank = L.rank_of(game, main, extra, r["main"], r["extra"])
        if rank is None:
            st.write("Pas de gain sur ce tirage.")
        elif not r[f"r{rank}"] or not r[f"w{rank}"]:
            st.success(f"Combinaison du rang {rank}, sans gagnant enregistré à ce tirage : faites contrôler votre reçu.")
        else:
            st.success(f"Gain au rang {rank} : {L.euros(r[f'r{rank}'], 2)}"
                       + (" par mois (rente)" if game == "eurodreams" and rank <= 2 else ""))
        st.caption("Hors options (2nd tirage, Étoile+) et codes. Seul le reçu contrôlé par FDJ fait foi.")
    else:
        st.caption(f"Sélectionnez {G['n']} numéros et {G['m']} complément(s).")

with tabs[3]:
    b = C["backtest"]
    st.markdown(f"**Crescendo 19 h.** La décision a été rejouée avec les seules ventes connues avant chaque tirage : "
                f"{b['played']} tirages favorables sur {b['n']}. FDJ y a versé en moyenne **{b['paid']:.2f} € par € misé** "
                f"(minimum {b['worst']:.2f}), contre {b['skipped_paid']:.2f} € sur les autres. C'est une moyenne sur tous "
                "les joueurs, jackpots compris.")
    st.markdown("**Hasard.** Jouer les numéros « chauds » ou « en retard » ne donne pas plus de bons numéros :")
    st.dataframe(pd.DataFrame([{"Jeu": L.GAMES[k]["label"], "Tirages": r["n"], "Au hasard": round(r["expected"], 3),
                                "Chauds": round(r["hot"], 3), "En retard": round(r["cold"], 3), "Erreur type": round(r["se"], 3)}
                               for k, r in S["random"].items()]), hide_index=True, width="stretch")
    st.markdown("**Popularité.** Numéros les moins et les plus joués, d'après le nombre de gagnants :")
    st.dataframe(pd.DataFrame([{"Jeu": L.GAMES[k]["label"],
                                "Moins joués": ", ".join(map(str, np.argsort(r["weights"])[:8] + 1)),
                                "Plus joués": ", ".join(map(str, np.argsort(r["weights"])[::-1][:8] + 1)),
                                "Corrélation hors échantillon": round(r["corr"], 2)} for k, r in S["pop"].items()]),
                 hide_index=True, width="stretch")
    st.markdown("**Grand Loto (5 €).** Même mécanisme de redistribution ; montant réellement versé par grille :")
    st.dataframe(pd.DataFrame([{"Date": x["date"], "Versé par grille": L.euros(x["paid"], 2),
                                "Jackpot gagné": "oui" if x["won"] else "non"} for x in S["grandloto"][::-1]]),
                 hide_index=True, width="stretch")
