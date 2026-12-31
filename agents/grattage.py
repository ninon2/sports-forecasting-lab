"""Jeux à gratter FDJ (points de vente) : ce que rend vraiment chaque ticket, d'après les règlements officiels.

    python -m agents.grattage         # -> reports/grattage/rapport.md

Le tableau de lots est fixé par bloc de tickets : retour et probabilités sont exacts AU LANCEMENT d'une émission.
FDJ ne publie pas les lots restants : impossible de savoir si un gros lot est déjà parti.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from datetime import date, datetime

from core.config import ROOT

PAGE = "https://www.fdj.fr/infos/reglements"
OUT_DIR = ROOT / "reports" / "grattage"
MONTHS = {m: i for i, m in enumerate(["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
                                      "septembre", "octobre", "novembre", "decembre"], 1)}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9]", "", s)


def _n(s: str) -> float:
    return float(re.sub(r"\s", "", s).replace(",", "."))


def parse_rule(text: str) -> dict:
    """Prix, tickets par bloc et lots ; ValueError si le total ne se vérifie pas."""
    text = text.replace("\u202f", " ").replace("\xa0", " ")
    price = re.search(r"prix de vente[^€]{0,140}?(\d+(?:,\d+)?)\s*(?:€|euro)", text, re.I)
    block = re.search(r"blocs?\s+de\s+(\d[\d\s]*\d)", text, re.I)
    prizes = [(_n(b), int(_n(a))) for a, b in re.findall(r"(\d[\d ]*?)\s+lots?\s+de\s+(\d[\d ]*(?:,\d+)?)\s*€", text)]
    if not prizes:                                      # présentation en colonnes : nombre, montant €, total €
        rows = re.findall(r"^\s*(\d[\d ]*?)\s{2,}(\d[\d ]*(?:,\d+)?)\s*€\s+(\d[\d ]*(?:,\d+)?)\s*€", text, re.M)
        prizes = [(_n(b), int(_n(a))) for a, b, c in rows if abs(_n(a) * _n(b) - _n(c)) < 1]
    total = re.search(r"(\d[\d ]*?)\s+lots?\s+formant\s+un(?:\s+montant)?\s+total\s+de\s+(\d[\d ]*(?:,\d+)?)\s*€", text)
    if not (price and block and prizes and total):
        raise ValueError("tableau de lots introuvable")
    if sum(n for _, n in prizes) != int(_n(total.group(1))) or abs(sum(a * n for a, n in prizes) - _n(total.group(2))) > 1:
        raise ValueError("tableau de lots incohérent avec le total annoncé")
    return {"price": _n(price.group(1)), "tickets": int(_n(block.group(1))), "prizes": prizes}


def value(r: dict) -> dict:
    cost, top = r["price"] * r["tickets"], max(a for a, _ in r["prizes"])
    n_top = sum(n for a, n in r["prizes"] if a == top)
    paid = sum(a * n for a, n in r["prizes"])
    return {"return": paid / cost, "return_without_top": (paid - top * n_top) / cost,
            "p_any": sum(n for _, n in r["prizes"]) / r["tickets"],
            "p_profit": sum(n for a, n in r["prizes"] if a > r["price"]) / r["tickets"],
            "top": top, "one_in_top": r["tickets"] / n_top, "mean_loss": r["price"] - paid / r["tickets"]}


def applicable(text: str) -> date:
    """Date d'application écrite en tête du règlement (date.min si absente : version la plus ancienne)."""
    m = re.search(r"applicable à compter du\s+(\d{1,2})(?:er)?\s+(\S+)\s+(\d{4})", text, re.I)
    return date(int(m.group(3)), MONTHS[norm(m.group(2)).lower()], int(m.group(1))) if m else date.min


def in_force(subtitle: str, today: date) -> bool:
    m = re.search(r"(\d\d)/(\d\d)/(\d{4})", subtitle)
    if not m:
        return True
    d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return today <= d if re.search(r"jusqu", subtitle, re.I) else today >= d


def on_sale(text: str, today: date) -> set[str]:
    """Jeux ayant au moins une émission en vente, d'après la liste officielle « Validité des tickets »."""
    out = set()
    for line in text.splitlines():
        m = re.match(r"\s*(.+?)\s{2,}\d{3}\s+\d{2}\s+(.*)", line)
        if not m:
            continue
        ds = [date(int(y), MONTHS[norm(mo).lower()], int(d)) for d, mo, y in
              re.findall(r"(\d{1,2})(?:er)?\s+([a-zûéô]+)\s+(\d{4})", m.group(2)) if int(d) and norm(mo).lower() in MONTHS]
        ds = [d for d in ds if d.year > 1900]           # « samedi 0 janvier 1900 » = case vide
        if ds and ds[0] <= today and (len(ds) == 1 or ds[1] >= today):
            out.add(norm(m.group(1)))
    return out


def _pdf(url: str) -> str:
    import requests
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(r.content)
        f.flush()
        return subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True, check=True, timeout=30).stdout.decode()


def run(log=print, today: date | None = None) -> dict:
    import requests
    from concurrent.futures import ThreadPoolExecutor
    today = today or date.today()
    html = requests.get(PAGE, timeout=40, headers={"User-Agent": "Mozilla/5.0"}).text.replace('\\"', '"')
    a = html.find('"title":"Règlements particuliers des jeux de grattage en point de vente"')
    b = html.find('"title":"Règlements particuliers des jeux de grattage sur Internet"')
    sale = re.search(r'https://[^"]+/Forclos[^"]*\.pdf', html)
    if a < 0 or b < a or not sale:
        raise ValueError("page des règlements FDJ inattendue")
    items = re.findall(r'"title":"([^"]+)","subTitle":"([^"]*)","href":"([^"]+\.pdf)"', html[a:b])
    selling = on_sale(_pdf(sale.group(0)), today)
    if not selling:
        raise ValueError("liste des tickets en vente illisible")
    wanted = []
    for title, sub, url in items:
        name = re.sub(r"(?i)^\s*r[èe]glement\s+(?:particulier\s+)?(?:du jeu\s+)?|\s*\(.*?\)\s*", "", title).strip(" «»")
        name = re.sub(r"\s+20\d\d$", "", name)
        if norm(name) in selling and in_force(sub, today):
            wanted.append((name, url))

    def one(item):
        name, url = item
        try:
            text = _pdf(url)
            since = applicable(text)
        except Exception as exc:
            log(f"[grattage] {name} : règlement non téléchargé ({exc})")
            return None
        try:
            r = parse_rule(text)
            return since, {"name": name, "url": url, "price": r["price"], **value(r)}
        except ValueError as exc:
            log(f"[grattage] {name} : règlement non lu ({exc})")
            return since, {"name": name, "url": url, "price": None}
    with ThreadPoolExecutor(4) as ex:
        found = [f for f in ex.map(one, wanted) if f and f[0] <= today]
    latest: dict[str, dict] = {}
    for _, g in sorted(found, key=lambda f: f[0]):       # la version la plus récente en vigueur l'emporte
        latest[norm(g["name"])] = g
    games = [g for g in latest.values() if g["price"]]   # dernière version illisible : jeu signalé, pas l'ancienne
    if not games:
        raise ValueError("aucun règlement lisible")
    games.sort(key=lambda g: -g["return"])
    done = {norm(g["name"]) for g in games}
    out = {"updated": datetime.now().isoformat(timespec="minutes"), "games": games, "missing": sorted(selling - done)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "resume.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (OUT_DIR / "rapport.md").write_text(render(out), encoding="utf-8")
    log(f"[grattage] {len(games)} jeux en vente analysés, {len(out['missing'])} sans règlement lisible → {OUT_DIR / 'rapport.md'}")
    return out


def render(s: dict) -> str:
    out = ["# Jeux à gratter en vente — ce que rend chaque ticket", "",
           "> Tous les tickets sont perdants en moyenne. Le classement dit seulement où l'on perd le moins vite.", "",
           "| Jeu | Prix | Retour | Retour sans le gros lot | Gagner plus que sa mise | Gros lot | 1 chance sur | Perte moyenne |",
           "|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{x:,.0f}".replace(",", " ")  # noqa: E731
    out += [f"| {g['name']} | {g['price']:.0f} € | {g['return']:.1%} | {g['return_without_top']:.1%} | {g['p_profit']:.1%} | "
            f"{f(g['top'])} € | {f(g['one_in_top'])} | {g['mean_loss']:.2f} € |" for g in s["games"]]
    if s["missing"]:
        out += ["", f"En vente mais sans règlement exploitable : {', '.join(s['missing'])}."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    run()
    sys.exit(0)
