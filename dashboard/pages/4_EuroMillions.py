"""Page « EuroMillions » : valeur d'une grille, option Étoile+, numéros délaissés, vérification."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents import euromillions as E  # noqa: E402
from agents import loterie as L  # noqa: E402

st.set_page_config(page_title="EuroMillions", layout="wide")
st.title("EuroMillions – My Million")
st.warning("Les tirages sont aléatoires : aucun numéro n'est plus probable qu'un autre, et une grille perd en moyenne. "
           "Ne jouez que ce que vous acceptez de perdre. Aide : Joueurs Info Service, 09 74 75 13 13.")
FILE = E.OUT_DIR / "resume.json"
if st.sidebar.button("Actualiser (FDJ)"):
    with st.spinner("Téléchargement des tirages…"):
        bad = E.main([], log=lambda *_: None)
    (st.sidebar.error if bad else st.sidebar.success)("FDJ inaccessible, anciennes données conservées" if bad else "Tirages à jour")
if not FILE.exists():
    st.info("Aucune donnée : cliquez sur « Actualiser » dans la barre latérale.")
    st.stop()
S, D = json.loads(FILE.read_text()), L.load("euromillions")
if S["rule_ok"] is not True:
    st.error("Règlement FDJ modifié ou non vérifié : contrôlez les règles sur fdj.fr avant de vous fier aux calculs.")
st.caption(f"Dernier tirage connu : {pd.Timestamp(S['last_draw']):%d/%m/%Y}.")
tabs = st.tabs(["Valeur d'une grille", "Générer des grilles", "Vérifier une grille", "Preuves"])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    jackpot = c1.number_input("Jackpot (M€)", 17.0, 250.0, float(S["jackpot"] / 1e6), 1.0,
                              help="Prérempli avec l'annonce de fdj.fr" if S["announced"] else "Annonce non lue : à saisir")
    grids = c2.slider("Nombre de grilles", 1, 20, 1)
    option = c3.checkbox("Option Étoile+ (+1 € par grille)")
    v = L.grid_value("euromillions", D, jackpot * 1e6)
    sim = E.simulate(grids, S["prizes"], S["star_prizes"], option, seed=0)
    ev = v["ev"] + (S["option"] if option else 0)
    price = v["price"] + (E.STAR_PRICE if option else 0)
    m = st.columns(4)
    m[0].metric("Mise", L.euros(sim["cost"], 2))
    m[1].metric("Rendu en moyenne", L.euros(grids * ev, 2), help="Jackpot et code My Million compris")
    m[2].metric("Part des mises rendue", f"{ev / price:.0%}")
    m[3].metric("Risque de perdre de l'argent", f"{sim['p_loss']:.0%}")
    st.markdown(f"Risque de ne rien toucher du tout : **{sim['p_nothing']:.0%}**. Jackpot : **1 chance sur {round(139_838_160 / grids):,}**.".replace(",", " "))
    st.markdown(f"""
- Il faudrait un jackpot d'environ **{L.euros(S['break_even'])}** pour qu'une grille vaille son prix. Le jeu est plafonné à 250 M€ : elle ne le vaut donc jamais.
- L'option Étoile+ rend en moyenne **{L.euros(S['option'], 2)} pour 1 €** : moins mauvaise que la grille elle-même, mais perdante aussi.
""")
    st.subheader("Prix d'une grille multiple")
    a, b = st.columns(2)
    n, s = a.slider("Numéros cochés", 5, 10, 5), b.slider("Étoiles cochées", 2, 12, 2)
    st.markdown(f"Coût calculé : **{L.euros(E.multiple_cost(n, s, option), 2)}**, soit exactement autant de grilles simples. "
                "Une grille multiple n'améliore pas la part rendue, et FDJ n'accepte pas toutes les combinaisons.")

with tabs[1]:
    count = st.slider("Combien de grilles ?", 1, 20, 3)
    if st.button("Générer", type="primary"):
        g = L.make_grids("euromillions", count, np.array(S["weights"]), extra_weights=np.array(S["star_weights"]))
        st.dataframe(pd.DataFrame([{"Numéros": " - ".join(map(str, x["main"])), "Étoiles": " - ".join(map(str, x["extra"]))} for x in g]),
                     hide_index=True, width="stretch")
    b = S["backtest"]
    st.info(f"Mêmes chances de gagner que toute autre grille, mais des numéros peu joués, donc moins de partage. Sur {b['draws']} tirages "
            f"de test, elles ont rapporté {b['unpopular']:.2f} € contre {b['random']:.2f} € au hasard, hors trois premiers rangs : "
            "un petit écart, loin de rembourser les 2,50 €.")

with tabs[2]:
    c1, c2, c3 = st.columns(3)
    k = c1.selectbox("Tirage", D.index[::-1], format_func=lambda i: f"{D['dt'][i]:%d/%m/%Y}")
    main = c2.multiselect("Vos 5 numéros", list(range(1, 51)), max_selections=5)
    stars = c3.multiselect("Vos 2 étoiles", list(range(1, 13)), max_selections=2)
    r = D.loc[k]
    st.write(f"Tirage : **{' - '.join(map(str, sorted(r['main'])))}**, étoiles **{' - '.join(map(str, sorted(r['extra'])))}**")
    if len(main) == 5 and len(stars) == 2:
        rank = L.rank_of("euromillions", main, stars, r["main"], r["extra"])
        if rank is None:
            st.write("Pas de gain à EuroMillions sur ce tirage.")
        elif not r[f"w{rank}"]:
            st.success(f"Combinaison du rang {rank}, sans gagnant enregistré : faites contrôler votre reçu.")
        else:
            st.success(f"Gain au rang {rank} : {L.euros(r[f'r{rank}'], 2)}")
        st.caption("Hors Étoile+ et My Million. Seul le reçu contrôlé par FDJ fait foi.")
    else:
        st.caption("Sélectionnez 5 numéros et 2 étoiles.")

with tabs[3]:
    r, b = S["random"], S["backtest"]
    st.markdown(f"**Hasard, sur {r['n']} tirages.** Bons numéros par grille : {r['expected']:.3f} attendus au hasard, {r['hot']:.3f} avec les "
                f"numéros « chauds », {r['cold']:.3f} avec les « en retard » (erreur type ±{r['se']:.3f}). Aucune méthode ne fait mieux que le hasard.")
    st.markdown(f"**Numéros délaissés.** Écart de {b['gain']:+.3f} € par grille (erreur type ±{b['se']:.3f}) sur {b['draws']} tirages non utilisés "
                "pour l'apprentissage, rangs 4 à 13 : probable, mais pas certain.")
    o, so = np.argsort(S["weights"]) + 1, np.argsort(S["star_weights"]) + 1
    st.dataframe(pd.DataFrame([{"": "Numéros", "Moins joués": ", ".join(map(str, o[:10])), "Plus joués": ", ".join(map(str, o[::-1][:10])),
                                "Corrélation hors échantillon": round(S["corr"], 2)},
                               {"": "Étoiles", "Moins joués": ", ".join(map(str, so[:4])), "Plus joués": ", ".join(map(str, so[::-1][:4])),
                                "Corrélation hors échantillon": round(S["star_corr"], 2)}]), hide_index=True, width="stretch")
