import numpy as np

from agents import lf7_ticket as T
from agents import lotofoot as F


def test_enumeration_matches_the_reference_calculation():
    p, q = np.tile([0.5, 0.27, 0.23], (7, 1)), np.tile([0.6, 0.22, 0.18], (7, 1))
    _, central, _, _ = T.evaluate(p, p, q, 160_000, 0)
    ref = F.column_value(p, q, [0, 1, 0, 2, 0, 0, 0], F.pools(7, 160_000, 0), 160_000, F.CROWD)["ev"]
    i = next(i for i, r in enumerate(T.RES) if r.tolist() == [0, 1, 0, 2, 0, 0, 0])
    assert np.isclose(central[i], ref)


def test_no_ticket_when_the_public_is_right():
    p = np.tile([0.45, 0.30, 0.25], (7, 1))
    worst, _, prob, _ = T.evaluate(p, p, p, 160_000, 0)
    assert all(worst[c] >= 1 for c in T.choose(worst, prob, 8))
    assert (worst < 1).mean() > 0.9
