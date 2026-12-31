"""Page « Keno » : retour exact de chaque formule, simulation et vérification d'une grille."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents import keno as K  # noqa: E402
from agents.loterie import euros  # noqa: E402

st.set_page_config(page_title="Keno", layout="wide")
st.title("Keno")
st.warning("Toutes les formules perdent en moyenne. Les gains sont fixes : aucun numéro n'est meilleur qu'un autre. "
           "Ne jouez que ce que vous acceptez de perdre. Aide : Joueurs Info Service, 09 74 75 13 13.")
FILE = K.OUT_DIR / "resume.json"
if st.sidebar.button("Actualiser (FDJ)"):
    with st.spinner("Téléchargement des tirages…"):
        K.rules_page.cache_clear()
        bad = K.main([], log=lambda *_: None)
    (st.sidebar.error if bad else st.sidebar.success)("FDJ inaccessible, anciennes données conservées" if bad else "Tirages à jour")
if not FILE.exists():
    st.info("Aucune donnée : cliquez sur « Actualiser » dans la barre latérale.")
    st.stop()
S, D = json.loads(FILE.read_text()), K.load()
if S["rule_ok"] is not True:
    st.error("Règlement FDJ modifié ou non vérifié : le tableau de gains utilisé ici est peut-être périmé.")
st.caption(f"Dernier tirage connu : {pd.Timestamp(S['last_draw']):%d/%m/%Y}. Tableau de gains du règlement du {K.RULE_DATE:%d/%m/%Y}.")
tabs = st.tabs(["Comment jouer", "Vérifier une grille", "Preuves"])

with tabs[0]:
    rows = []
    for n in sorted(K.TABLE):
        a, b = K.value(n), K.value(n, True)
        rows.append({"Numéros cochés": n, "Part rendue (%)": 100 * a["return"], "Avec Multiplicateur (%)": 100 * b["return"],
                     "Toucher un gain (%)": 100 * a["p_any"], "Gagner plus que sa mise (%)": 100 * a["p_profit"],
                     "Gros lot pour 1 € (€)": a["top"], "Gros lot : 1 chance sur": round(a["one_in_top"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in rows[0] if c.endswith("(%)")}
                 | {c: st.column_config.NumberColumn(format="localized", step=1) for c in ("Gros lot pour 1 € (€)", "Gros lot : 1 chance sur")})
    st.markdown("Le moins mauvais choix est **4 numéros avec le Multiplicateur**. L'option double la mise mais multiplie les gains par 2,45 en "
                "moyenne. À budget égal, mieux vaut donc 1 € avec l'option que 2 € sans ; mais ajouter l'option à une mise "
                "inchangée augmente la perte totale en euros.")
    st.subheader("Combien vais-je perdre ?")
    c = st.columns(4)
    n = c[0].selectbox("Numéros cochés", sorted(K.TABLE))
    stake = c[1].selectbox("Mise de base (€)", [1, 2, 3, 5, 10])
    draws = c[2].slider("Nombre de tirages (un par soir)", 1, 60, 7)
    mult = c[3].checkbox("Multiplicateur (mise doublée)")
    sim, v = K.simulate(n, draws, stake, mult, seed=0), K.value(n, mult)
    m = st.columns(4)
    m[0].metric("Mise totale", euros(sim["cost"]))
    m[1].metric("Perte moyenne", euros(sim["cost"] * (1 - v["return"]), 2))
    m[2].metric("Risque de finir perdant", f"{sim['p_loss']:.0%}")
    m[3].metric("Résultat médian", euros(sim["median"], 2))
    st.caption(f"8 fois sur 10, le résultat se situe entre {euros(sim['p10'], 2)} et {euros(sim['p90'], 2)}. "
               "La perte moyenne compte le gros lot, que presque personne ne touche.")

with tabs[1]:
    c = st.columns(3)
    k = c[0].selectbox("Tirage", D.index[::-1], format_func=lambda i: f"{D['dt'][i]:%d/%m/%Y}")
    mine = c[1].multiselect("Vos numéros (4 à 10)", list(range(1, K.N + 1)), max_selections=10)
    base = c[2].selectbox("Mise de base", [1, 2, 3, 5, 10], format_func=lambda x: f"{x} €")
    with_mult = c[2].checkbox("J'avais pris le Multiplicateur")
    r = D.loc[k]
    st.write(f"Tirage : **{' - '.join(map(str, sorted(r['main'])))}** ; Multiplicateur **x{r['coef']}**")
    if len(mine) >= 4:
        found, gain = len(set(mine) & set(r["main"])), K.payout(mine, r["main"], base, r["coef"] if with_mult else 1)
        (st.success if gain else st.write)(f"{found} bon(s) numéro(s) sur {len(mine)} : " + (f"gain de {euros(gain)}" if gain else "pas de gain"))
        st.caption("Hors Numéro7 et plafonnement exceptionnel des gains. Seul le reçu contrôlé par FDJ fait foi.")
        if r["dt"] < pd.Timestamp(K.RULE_DATE):
            st.caption("Ce tirage est antérieur au règlement utilisé ici : le tableau de gains pouvait être différent.")
    else:
        st.caption("Sélectionnez entre 4 et 10 numéros.")

with tabs[2]:
    r = S["random"]
    st.markdown(f"**Hasard, sur {r['n']} tirages.** Une sélection de 16 numéros en trouve {r['expected']:.2f} en moyenne au hasard, {r['hot']:.2f} avec les "
                f"« chauds », {r['cold']:.2f} avec les « en retard » (erreur type ±{r['se']:.2f}). Aucune méthode ne fait mieux que le hasard.")
    st.markdown("**Contrôle du calcul.** Part des mises rendue par 5 000 grilles au hasard, rejouées sur ces vrais tirages avec le tableau de "
                "gains actuel. Aux formules à 8, 9 et 10 numéros, l'écart vient surtout des très gros lots, trop rares pour cet échantillon.")
    st.dataframe(pd.DataFrame([{"Numéros cochés": int(n), "Théorie": f"{K.value(int(n))['return']:.1%}", "Vrais tirages": f"{x:.1%}"}
                               for n, x in sorted(S["backtest"].items(), key=lambda i: int(i[0]))]), hide_index=True, width="stretch")
