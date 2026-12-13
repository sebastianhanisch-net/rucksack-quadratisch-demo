"""Randfälle (DEMO-PLAYBOOK §12): n = 1, Budget knapp, keine Synergien, keine Eigenwerte, vollständiger Graph, Gleichstände, Optimum 0, negative Synergien."""

from fractions import Fraction

import numpy as np
import pytest

import rqk_constants as C
import rqk_evaluation as EV
import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
import rqk_modell as M
import rqk_rng as R
import rqk_schranken as S


def test_eine_massnahme():
    P, w = np.array([[7]], dtype=np.int64), np.array([3], dtype=np.int64)
    assert X.aufzaehlung(P, w, 3)["opt"] == 7
    assert M.lp_wert(P, w, 3, "A") == pytest.approx(7.0) and M.lp_wert(P, w, 3, "B") == pytest.approx(7.0)
    assert S.zerlegung_schranke(P, w, 3) == pytest.approx(7.0)
    assert float(S.lagrange_schranke(P, w, 3)["L"]) == pytest.approx(7.0)


def test_zwei_massnahmen_genau_zwei():
    P, w = np.array([[1, 10], [0, 1]], dtype=np.int64), np.array([2, 2], dtype=np.int64)
    assert X.aufzaehlung(P, w, 4)["opt"] == 12
    assert X.aufzaehlung(P, w, 3)["opt"] == 1  # nur eine passt: Gleichstand, kleinster Index


def test_budget_gleich_den_groessten_einzelkosten():
    P, w, c = I.erzeuge(10, 50, "Z", 25, 9000, 0)
    assert c >= int(w.max())
    assert X.aufzaehlung(P, w, c)["opt"] > 0


def test_keine_synergien_lp_a_und_b_gleich_dem_rucksack(mini):
    P, w, C_ = mini
    Q = np.diag(np.diag(P))
    opt = X.knap01(list(np.diag(Q)), list(w), C_)
    assert X.aufzaehlung(Q, w, C_)["opt"] == opt == 9  # {0,1} 5 + 4 (Kosten 4), {0,1,3} bringt 0 mehr
    assert M.lp_wert(Q, w, C_, "A") >= opt - 1e-9
    assert S.zerlegung_schranke(Q, w, C_) == pytest.approx(opt)


def test_keine_eigenwerte_greedy_bleibt_bei_null():
    P, w, c = I.erzeuge(14, 50, "Z", 50, 9000, 0, eigen0=True)
    assert (np.diag(P) == 0).all()
    g = H.greedy(P, w, c)
    assert H.wert_der_auswahl(P, w, g)[0] == 0
    assert X.aufzaehlung(P, w, c)["opt"] > 0


def test_optimum_null_alles_null():
    P, w = np.zeros((3, 3), dtype=np.int64), np.array([1, 1, 1], dtype=np.int64)
    assert X.aufzaehlung(P, w, 2)["opt"] == 0
    kind, text = EV.verdict_form(0, float("nan"), float("nan"))
    assert kind == "warning" and "0" in text
    assert EV.kategorie_heuristik(0, 0, 0, 0) == "undefiniert"
    assert EV.kategorie_zerlegung(0, 0.0, 0.0) == "undefiniert"


def test_vollstaendiger_graph_formeln():
    for n, k in ((6, 3), (8, 4), (9, 2), (10, 5)):
        r = EV.kardinalitaet(n, k)
        assert r["opt"] == k * (k - 1) // 2
        assert r["lp_a"] == pytest.approx((n - 1) * k / 2)
        assert r["lp_b"] == pytest.approx(k * (k - 1) / 2)


def test_gleichstand_waehlt_den_kleinsten_index():
    P, w = np.zeros((3, 3), dtype=np.int64), np.ones(3, dtype=np.int64)
    P[0, 0] = P[1, 1] = P[2, 2] = 5
    a = X.aufzaehlung(P, w, 1)
    assert a["opt"] == 5 and a["auswahl"] == [0] and a["anzahl"] == 3


def test_negative_synergie_wird_abgelehnt():
    P = np.array([[3, -5], [0, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        M.baue_lp(P, np.ones(2, dtype=np.int64), 2, "A")
    with pytest.raises(ValueError):
        S.schnitt_auswahl(P, [3, 3])


def test_gegenbeispiel_negative_synergie_aufzaehlung_kennt_die_strafe():
    P, w = np.array(C.GEGENBEISPIEL_P, dtype=np.int64), np.ones(3, dtype=np.int64)
    assert X.aufzaehlung(P, w, 3)["opt"] == 3
    assert X.wert_gewicht(P, w, [0, 1])[0] == 1
    wert, _ = S.schnitt_auswahl(np.where(P > 0, P, 0), [3, 3, 0])
    assert wert == 6  # das Schnittmodell kennt die Strafe nicht


def test_zu_grosses_n_fuer_die_aufzaehlung_wird_abgelehnt():
    n = X.AUFZAEHLUNG_N_MAX + 1
    with pytest.raises(ValueError):
        X.alle_werte(np.zeros((n, n), dtype=np.int64), np.ones(n, dtype=np.int64))


def test_lagrange_ohne_bindendes_budget():
    P, w = np.array([[2, 1], [0, 2]], dtype=np.int64), np.array([1, 1], dtype=np.int64)
    lag = S.lagrange_schranke(P, w, 5)
    assert lag["lam"] == Fraction(0) and lag["L"] == 5


def test_heuristiken_sind_bei_gleichem_zufalls_seed_gleich():
    P, w, c = I.erzeuge(12, 75, "E", 25, 9000, 0)
    a = H.mehrfachstart(P, w, c, R.SplitMix64(5), 20)
    b = H.mehrfachstart(P, w, c, R.SplitMix64(5), 20)
    assert list(a) == list(b)
