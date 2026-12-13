"""Handbeispiel (sieben erfundene Maßnahmen) und kleine Fälle: jede Zahl von Hand gerechnet, nicht aus dem Code abgeschrieben.

Maßnahmen M1 bis M7 = Index 0 bis 6; Eigenwerte und Synergien stehen in P (obere Dreiecksmatrix). Die Wahrheit ist die Aufzählung aller 2^7 Auswahlen."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

import rqk_exakt as X
import rqk_modell as M
import rqk_schranken as S

PB = np.array([[0, 6, 8, 7, 0, 0, 4],
               [0, 6, 5, 1, 9, 7, 2],
               [0, 0, 3, 2, 4, 7, 9],
               [0, 0, 0, 4, 0, 8, 4],
               [0, 0, 0, 0, 3, 3, 7],
               [0, 0, 0, 0, 0, 2, 1],
               [0, 0, 0, 0, 0, 0, 1]], dtype=np.int64)
GLEICH = (np.ones(7, dtype=np.int64), 3)                                   # alle Kosten 1, Budget 3
VERSCHIEDEN = (np.array([1, 2, 2, 3, 3, 4, 5], dtype=np.int64), 8)       # dieselben Paarwerte, andere Kosten


def test_gleiche_kosten_optimum_30_dreimal():
    w, C = GLEICH
    a = X.aufzaehlung(PB, w, C)
    assert a["opt"] == 30 and a["anzahl"] == 3
    # Handrechnung für {M2, M3, M5}: Eigenwerte 6 + 3 + 3, Synergien 5 (M2-M3) + 9 (M2-M5) + 4 (M3-M5)
    assert X.wert_gewicht(PB, w, [1, 2, 4]) == (6 + 3 + 3 + 5 + 9 + 4, 3) == (30, 3)
    beste = [s for k in range(8) for s in itertools.combinations(range(7), k) if X.wert_gewicht(PB, w, s) == (30, 3)]
    assert beste == [(1, 2, 4), (1, 2, 5), (1, 4, 5)]


def test_gleiche_kosten_lp_zerlegung_und_luecken():
    w, C = GLEICH
    assert M.lp_wert(PB, w, C, "A") == pytest.approx(339 / 7, rel=1e-9)
    assert M.lp_wert(PB, w, C, "B") == pytest.approx(32.4, rel=1e-9)
    assert S.zerlegung_schranke(PB, w, C) == 37.0
    assert [round(100 * (v - 30) / 30, 1) for v in (339 / 7, 32.4, 37)] == [61.4, 8.0, 23.3]


def test_gleiche_kosten_lagrange_gleich_lp_a():
    w, C = GLEICH
    lag = S.lagrange_schranke(PB, w, C)
    assert lag["L"] == Fraction(339, 7) and lag["lam"] == Fraction(113, 7)
    assert float(lag["L"]) == pytest.approx(M.lp_wert(PB, w, C, "A"), rel=1e-9)


def test_andere_kosten_dieselben_paarwerte():
    w, C = VERSCHIEDEN
    a = X.aufzaehlung(PB, w, C)
    assert a["opt"] == 44 and a["anzahl"] == 1 and a["auswahl"] == [0, 1, 2, 4]
    assert M.lp_wert(PB, w, C, "A") == pytest.approx(136 / 3, rel=1e-9)
    assert M.lp_wert(PB, w, C, "B") == pytest.approx(44.0, rel=1e-9)
    assert S.zerlegung_schranke(PB, w, C) == 49.5
    assert S.lagrange_schranke(PB, w, C)["L"] == Fraction(136, 3)
    assert round(100 * (136 / 3 - 44) / 44, 1) == 3.0


def test_schnitt_ohne_rucksackzeile_nimmt_alles_und_stimmt_mit_der_aufzaehlung():
    eigen = [int(PB[i, i]) for i in range(7)]
    wert, auswahl = S.schnitt_auswahl(PB, eigen)
    assert wert == 113 == int(PB.sum()) and auswahl == tuple(range(7))
    w = np.ones(7, dtype=np.int64)
    for preis in (0, 2, 5, 10, 16):
        v, s = S.schnitt_bei_preis(PB, w, Fraction(preis))
        assert v == max(X.wert_gewicht(PB, w, t)[0] - preis * len(t) for k in range(8) for t in itertools.combinations(range(7), k))
        assert X.wert_gewicht(PB, w, s)[0] - preis * len(s) == v


def test_gegenbeispiel_negative_synergie():
    PN = np.array([[3, -5, 0], [0, 3, 0], [0, 0, 0]], dtype=np.int64)
    w = np.ones(3, dtype=np.int64)
    assert X.wert_gewicht(PN, w, [0, 1])[0] == 3 + 3 - 5 == 1
    assert X.aufzaehlung(PN, w, 3)["opt"] == 3                                 # eine der beiden Maßnahmen allein
    with pytest.raises(ValueError):                                             # das Schnittmodell und die Linearisierung kennen nur Synergien >= 0
        S.schnitt_auswahl(PN, [3, 3, 0])
    with pytest.raises(ValueError):
        M.lp_wert(PN, w, 3, "A")
    # ohne die Strafe, nur mit den Gewinnen: das Schnittmodell meldet 6 statt 3
    PO = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 0]], dtype=np.int64)
    assert S.schnitt_auswahl(PO, [3, 3, 0])[0] == 6


def test_greedy_falle_ohne_eigenwerte():
    PG = np.zeros((3, 3), dtype=np.int64)
    PG[0, 1] = 10
    w = np.ones(3, dtype=np.int64)
    from rqk_heuristik import greedy, wert_der_auswahl

    assert X.aufzaehlung(PG, w, 2)["opt"] == 10
    assert wert_der_auswahl(PG, w, greedy(PG, w, 2))[0] == 0


@pytest.mark.parametrize("n, k", [(6, 3), (10, 5), (12, 4), (8, 4)])
def test_vollstaendiger_graph_einheitswerte(n, k):
    P = np.triu(np.ones((n, n), dtype=np.int64), 1)
    w = np.ones(n, dtype=np.int64)
    assert X.aufzaehlung(P, w, k)["opt"] == k * (k - 1) // 2
    assert M.lp_wert(P, w, k, "A") == pytest.approx((n - 1) * k / 2, rel=1e-9)
    assert M.lp_wert(P, w, k, "B") == pytest.approx(k * (k - 1) / 2, rel=1e-9)
    assert (M.lp_wert(P, w, k, "A") - k * (k - 1) / 2) / (k * (k - 1) / 2) == pytest.approx((n - k) / (k - 1), rel=1e-9)


def test_vollstaendiger_graph_achter_fall_hat_70_beste_auswahlen():
    P = np.triu(np.ones((8, 8), dtype=np.int64), 1)
    a = X.aufzaehlung(P, np.ones(8, dtype=np.int64), 4)
    assert a["opt"] == 6 and a["anzahl"] == 70                                 # C(8, 4)
