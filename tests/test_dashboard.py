"""Tests des pages du tableau de bord (streamlit.testing, sans navigateur ni réseau).

Deux niveaux :
- sans données (toujours exécuté, y compris en CI) : chaque page s'affiche, explique quoi faire et s'arrête proprement ;
- avec les données locales (ignoré si elles sont absentes, donc en CI) : chaque page se rend en entier sans exception
  et sans appel réseau.
"""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agents import euromillions, grattage, keno, loterie, lotofoot  # noqa: E402
from core import config  # noqa: E402

DASH = Path(__file__).resolve().parents[1] / "dashboard"
HELP = "Joueurs Info Service"

# page, titre attendu, (module, attribut du chemin de données), message affiché sans données, page de jeu ?
PAGES = [
    ("app.py", "Sports AI Research Lab", (config, "REPORTS"), "Aucun run trouvé", False),
    ("pages/1_Loteries.py", "Loteries", (loterie, "RAW"), "Aucun tirage enregistré", True),
    ("pages/2_Loto_Foot.py", "Loto Foot", (lotofoot, "OUT_DIR"), "Aucune grille enregistrée", True),
    ("pages/3_Jeux_a_gratter.py", "Jeux à gratter", (grattage, "OUT_DIR"), "Aucun règlement enregistré", True),
    ("pages/4_EuroMillions.py", "EuroMillions", (euromillions, "OUT_DIR"), "Aucune donnée", True),
    ("pages/5_Keno.py", "Keno", (keno, "OUT_DIR"), "Aucune donnée", True),
]
IDS = [p[0].split("/")[-1].removesuffix(".py") for p in PAGES]


def _has_local_data(page: str) -> bool:
    if page == "app.py":
        return any((config.REPORTS / "runs").glob("*/manifest.json"))
    if page.endswith("Loteries.py"):
        return all((loterie.RAW / f"{g}.csv").exists() for g in loterie.ARCHIVES)
    module = {"Loto_Foot": lotofoot, "gratter": grattage, "EuroMillions": euromillions, "Keno": keno}
    return next(m for k, m in module.items() if k in page).OUT_DIR.joinpath("resume.json").exists()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Une page ne doit rien télécharger à l'affichage : seul le bouton « Actualiser » le fait."""
    def refuse(*args, **kwargs):
        raise AssertionError("appel réseau pendant l'affichage d'une page")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(DASH / page), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


@pytest.mark.parametrize("page, title, target, empty_msg, is_game", PAGES, ids=IDS)
def test_page_without_data(page, title, target, empty_msg, is_game, tmp_path, monkeypatch):
    monkeypatch.setattr(*target, tmp_path / "vide")
    at = _run(page)
    messages = _texts(at.info) + " " + _texts(at.warning)
    assert empty_msg in messages
    if is_game:
        assert at.title[0].value.startswith(title)
        assert HELP in _texts(at.warning), "le message de prévention doit rester visible"


@pytest.mark.parametrize("page, title, target, empty_msg, is_game", PAGES, ids=IDS)
def test_page_with_local_data(page, title, target, empty_msg, is_game):
    if not _has_local_data(page):
        pytest.skip("données locales absentes (normal en CI : data/ et reports/ ne sont pas publiés)")
    at = _run(page)
    assert at.title[0].value.startswith(title)
    assert empty_msg not in _texts(at.info)
    assert len(at.dataframe) + len(at.table) > 0, "la page n'affiche aucun tableau"
    if is_game:
        assert HELP in _texts(at.warning)
