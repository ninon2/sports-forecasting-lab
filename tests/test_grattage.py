from datetime import date

import pytest

from agents import grattage as G

RULE = """Chaque émission de tickets est répartie en blocs de 1 000 de tickets. Le prix de vente du
ticket est fixé à 2 euros.
          Nombre de lots       Montant du lot      Total
              1 lot de              500 €           500 €
            100 lots de               5 €           500 €
            150 lots de               2 €           300 €
   251 lots formant un total de                   1 300 €
"""


def test_parse_and_value():
    r = G.parse_rule(RULE)
    assert (r["price"], r["tickets"], r["prizes"]) == (2.0, 1000, [(500.0, 1), (5.0, 100), (2.0, 150)])
    v = G.value(r)
    assert v["return"] == pytest.approx(0.65)
    assert v["p_any"] == pytest.approx(0.251)
    assert v["p_profit"] == pytest.approx(0.101)            # rembourser le ticket n'est pas gagner
    assert v["return_without_top"] == pytest.approx((500 + 300) / 2000)


def test_inconsistent_table_is_rejected():
    with pytest.raises(ValueError):
        G.parse_rule(RULE.replace("251 lots", "999 lots"))


@pytest.mark.parametrize("sub,ok", [("", True), ("Jusqu'au 01/06/2026", False), ("À partir du 01/06/2026", True),
                                    ("À partir du 04/01/2027", False), ("Jusqu’au 31/12/2026", True)])
def test_validity_dates(sub, ok):
    assert G.in_force(sub, date(2026, 12, 30)) is ok


COLUMNS = """(Applicable à compter du 5 octobre 2026)
Chaque émission de tickets est répartie en blocs de 15 000 000 tickets. Le prix de vente du
ticket est fixé à 5 euros.
       Nombre de lots                     Montant du lot                              Total
               2                                         500 000 €                     1 000 000        €
              20                                           1 000 €                        20 000        €
         200 000                                             100 €                    20 000 000        €
         232 016                                              25 €                     5 800 400        €
         485 744                                              15 €                     7 286 160        €
       1 839 344                                              10 €                    18 393 440        €
       2 757 126 lots formant un total de                                             52 500 000        €
"""


def test_parse_rule_written_as_plain_columns():
    r = G.parse_rule(COLUMNS)
    assert r["price"] == 5 and r["tickets"] == 15_000_000 and len(r["prizes"]) == 6
    assert G.value(r)["return"] == pytest.approx(0.70)


def test_applicable_date_selects_the_current_version():
    from datetime import date
    assert G.applicable(COLUMNS) == date(2026, 10, 5)
    assert G.applicable("sans date") == date.min
