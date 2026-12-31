"""Page « Jeux à gratter » : ce que rend chaque ticket en vente, d'après les règlements FDJ."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents import grattage as G  # noqa: E402
from agents.loterie import euros  # noqa: E402

st.set_page_config(page_title="Jeux à gratter", layout="wide")
st.title("Jeux à gratter")
st.warning("Tous les tickets sont perdants en moyenne : aucun choix ne rend ce jeu rentable. Cette page montre où l'on perd "
           "le moins. Aide : Joueurs Info Service, 09 74 75 13 13.")

FILE = G.OUT_DIR / "resume.json"
if st.sidebar.button("Actualiser les règlements (FDJ)"):
    with st.spinner("Lecture des règlements officiels…"):
        try:
            G.run(log=lambda *_: None)
            st.sidebar.success("Règlements à jour")
        except Exception as exc:
            st.sidebar.error(f"FDJ inaccessible, anciennes données conservées ({exc})")
if not FILE.exists():
    st.info("Aucun règlement enregistré : cliquez sur « Actualiser les règlements » dans la barre latérale.")
    st.stop()

S = json.loads(FILE.read_text())
D = pd.DataFrame(S["games"])
prices = sorted(D["price"].unique())
c1, c2 = st.columns(2)
keep = c1.multiselect("Prix du ticket (€)", prices, default=prices, format_func=lambda x: f"{x:.0f} €")
budget = c2.number_input("Budget (€)", 1, 500, 20)
V = D[D["price"].isin(keep) & (D["price"] <= budget)].copy()
if V.empty:
    st.info("Aucun jeu à ce prix dans ce budget.")
    st.stop()
V["n"] = (budget // V["price"]).astype(int)
V["loss"] = V["n"] * V["mean_loss"]
best = V.loc[V["return"].idxmax()]
m = st.columns(3)
m[0].metric("Meilleur retour", f"{best['return']:.1%}", help=best["name"])
m[1].metric("Perte moyenne avec ce budget", euros(best["loss"], 2), help=f"{best['n']} tickets {best['name']}")
m[2].metric("Tickets qui rapportent plus que leur prix", f"{best['p_profit']:.1%}", help=best["name"])
st.dataframe(pd.DataFrame({
    "Jeu": V["name"], "Prix (€)": V["price"], "Retour (%)": 100 * V["return"], "Retour sans le gros lot (%)": 100 * V["return_without_top"],
    "Ticket gagnant (%)": 100 * V["p_any"], "Gain supérieur au prix (%)": 100 * V["p_profit"], "Gros lot (€)": V["top"],
    "Gros lot : 1 chance sur": V["one_in_top"], "Tickets dans le budget": V["n"], "Perte moyenne du budget (€)": V["loss"],
    "Règlement": V["url"]}), hide_index=True, width="stretch", height=min(38 + 35 * len(V), 1000),
    column_config={"Règlement": st.column_config.LinkColumn(display_text="PDF"),
                   **{c: st.column_config.NumberColumn(format="%.1f") for c in ("Retour (%)", "Retour sans le gros lot (%)", "Ticket gagnant (%)", "Gain supérieur au prix (%)")},
                   **{c: st.column_config.NumberColumn(format="localized", step=1) for c in ("Gros lot (€)", "Gros lot : 1 chance sur")},
                   "Perte moyenne du budget (€)": st.column_config.NumberColumn(format="%.2f")})
if S["missing"]:
    st.caption(f"En vente, mais sans règlement exploitable : {', '.join(S['missing'])}.")
st.markdown(f"""
- « Ticket gagnant » compte aussi les simples remboursements ; « gain supérieur au prix » ne les compte pas.
- Les chiffres sont exacts pour un bloc complet de tickets. FDJ ne publie pas les lots restants : un gros lot peut déjà être parti.
- Un ticket perdant ne rend pas le suivant plus chanceux.
- Règlements lus le {pd.Timestamp(S['updated']):%d/%m/%Y}.
""")
