"""Page « Loto Foot » : issues délaissées par le public et valeur théorique des colonnes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents import lotofoot as F  # noqa: E402
from agents.loterie import euros  # noqa: E402

st.set_page_config(page_title="Loto Foot", layout="wide")
st.title("Loto Foot")
st.warning("Valeurs **théoriques** : aucun gain n'est démontré. La plupart des grilles perdent, même bien choisies. "
           "Ne jouez que ce que vous acceptez de perdre. Aide : Joueurs Info Service, 09 74 75 13 13.")

FILE = F.OUT_DIR / "resume.json"
if st.sidebar.button("Actualiser les grilles (FDJ)"):
    with st.spinner("Lecture des grilles, des cotes et des rapports…"):
        try:
            F.run(log=lambda *_: None)
            st.sidebar.success("Grilles à jour")
        except Exception as exc:
            st.sidebar.error(f"FDJ inaccessible, anciennes données conservées ({exc})")
if not FILE.exists():
    st.info("Aucune grille enregistrée : cliquez sur « Actualiser les grilles » dans la barre latérale.")
    st.stop()

S = json.loads(FILE.read_text())
taken, now = pd.Timestamp(S["taken_at"]), pd.Timestamp.now(tz="UTC")
st.caption(f"Relevé du {taken.tz_convert('Europe/Paris'):%d/%m/%Y à %H:%M}. La répartition des joueurs change jusqu'à la clôture : actualisez avant de jouer.")
if now - taken > pd.Timedelta(hours=6):
    st.error("Ce relevé a plus de 6 heures : actualisez-le avant de vous en servir.")
grids = [g for g in S["grids"] if pd.Timestamp(g["close"]) > now]
if not grids:
    st.info("Aucune grille ouverte dans le dernier relevé.")


def table(cols: list[tuple[str, dict]]) -> pd.DataFrame:
    return pd.DataFrame([{"Colonne": name, "Pronostics": " ".join(F.signs(c["col"])), "Valeur théorique par €": euros(c["ev"], 2),
                          "Valeur prudente": euros(c["ev_prudent"], 2), "Sans le rang 1": euros(c["ev_no_first"], 2),
                          "Chance de toucher un rang": f"{c['p_win']:.1%}",
                          "Rang 1 : 1 chance sur": f"{1 / c['p_first']:,.0f}".replace(",", " ")} for name, c in cols])


tabs = st.tabs([f"LF{g['game']} n° {g['number']} · {F._local(g['close'])}" for g in grids] + ["Suivi et méthode"])
for tab, g in zip(tabs, grids):
    with tab:
        p, q = np.array(g["p"]), np.array(g["q"])
        pool, errors = F.pools(g["game"], g["stakes"], g["jackpot"]), len(F.SHARES[g["game"]]) - 1
        m = st.columns(4)
        m[0].metric("Clôture", F._local(g["close"]))
        m[1].metric("Mises attendues", euros(g["stakes"]), help="Estimées sur les grilles passées comparables")
        m[2].metric("Jackpot garanti au rang 1", euros(g["jackpot"]) if g["jackpot"] else "aucun")
        m[3].metric("Meilleure valeur prudente par €", euros(g["best"][0]["ev_prudent"], 2) if g["reliable"] else "—")
        if not g["reliable"]:
            st.error("Cotes manquantes ou trop peu de joueurs pour l'instant : aucun calcul fiable. Revenez plus près de la clôture.")
            continue
        elif g["play"]:
            st.info("Valeur prudente au-dessus de la mise, **selon le modèle seulement**. Ce n'est pas encore confirmé par le suivi.")
        else:
            st.info("Valeur prudente inférieure ou proche de la mise : mieux vaut passer cette grille.")
        st.dataframe(table([(f"Conseil {i}", c) for i, c in enumerate(g["best"], 1)] + [("Tous les favoris", g["favourites"])]),
                     hide_index=True, width="stretch")
        n = st.slider("Nombre de colonnes conseillées jouées (1 € chacune)", 1, len(g["best"]), 1, key=f"n{g['key']}")
        lose = 1 - F.p_any_win(p, [c["col"] for c in g["best"][:n]], errors)
        st.markdown(f"Mise : **{euros(n)}**. Risque de ne rien toucher : **{lose:.0%}**.")
        rows = []
        for name, pp, qq in zip(g["matches"], p, q):
            r = {"Match": name}
            for i, s in enumerate(F.SIGNS):
                r[f"{s} : probabilité"], r[f"{s} : joué"] = f"{pp[i]:.0%}", f"{qq[i]:.0%}"
            d = int(np.argmax(pp / qq))
            r["Issue la plus délaissée"] = f"{F.SIGNS[d]} (×{pp[d] / qq[d]:.1f})"
            rows.append(r)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        mine = st.text_input(f"Évaluer ma colonne ({g['game']} signes 1, N ou 2)", key=f"c{g['key']}").upper().replace(" ", "")
        if mine and (len(mine) != g["game"] or set(mine) - set(F.SIGNS)):
            st.error(f"Entrez exactement {g['game']} signes parmi 1, N et 2.")
        elif mine:
            st.dataframe(table([("Ma colonne", F.assess(p, q, [F.SIGNS.index(s) for s in mine], pool, g["stakes"]))]), hide_index=True)

with tabs[-1]:
    st.subheader("Suivi prospectif")
    st.markdown(f"Chaque conseil est enregistré avant la clôture, puis noté avec les vrais rapports. Il faut environ {S['score']['needed']} grilles pour conclure.")
    for kind, label in (("conseil", "Premier conseil"), ("favoris", "Tous les favoris")):
        s = S["score"].get(kind)
        st.markdown(f"- {label} : " + (f"{s['n']} grilles notées, {euros(s['return'], 2)} rendus par € misé" if s else "aucune grille notée pour l'instant"))
    st.subheader("Méthode et limites")
    st.markdown("""
- FDJ redistribue 70 % des mises entre les gagnants. Une colonne probable **et** peu jouée se partage entre moins de joueurs.
- Les probabilités viennent des cotes 1/N/2 de FDJ, marge retirée. Si elles se trompent, la valeur affichée aussi.
- Le partage tient compte des joueurs qui suivent les favoris, ajusté sur seulement 34 grilles passées : c'est le point le plus incertain.
- Valeur prudente : la plus basse de quatre scénarios (cotes justes ou à mi-chemin du public, joueurs indépendants ou suivant les favoris).
- FDJ efface la répartition des grilles passées : la sélection de colonnes n'a donc pas pu être testée sur l'historique.
""")
