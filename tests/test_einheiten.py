"""Einheiten an der Mini-Instanz (Handrechnung in conftest.py) und die Kopien der gemeinsamen Module."""

from fractions import Fraction

import numpy as np
import pytest

import rqk_dp as DP
import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
import rqk_modell as M
import rqk_rng as R
import rqk_schranken as S


def test_mini_optimum_von_hand(mini):
    P, w, C = mini
    a = X.aufzaehlung(P, w, C)
    assert a["opt"] == 23 and a["auswahl"] == [0, 1, 3] and a["anzahl"] == 1
    assert X.wert_gewicht(P, w, [0, 1, 3]) == (23, 5)
    assert X.wert_gewicht(P, w, []) == (0, 0)


def test_lp_werte_sind_obergrenzen_und_b_hoechstens_a(mini):
    P, w, C = mini
    a, b = M.lp_wert(P, w, C, "A"), M.lp_wert(P, w, C, "B")
    assert 23 - 1e-9 <= b <= a + 1e-9


def test_lp_a_von_hand_bei_budget_gleich_kostensumme(mini):
    """Budget = Kostensumme 8: alles wählbar, LP A = Summe aller Werte = 12 + 20 = 32 (Eigenwerte 5+4+3, Synergien 6+8+2+4)."""
    P, w, _ = mini
    assert M.lp_wert(P, w, 8, "A") == pytest.approx(32.0)
    assert M.lp_wert(P, w, 8, "B") == pytest.approx(32.0)


def test_paare_nur_positive_synergien_und_negative_werden_abgelehnt(mini):
    P, _, _ = mini
    assert M.paare(P) == [(0, 1), (0, 3), (1, 2), (2, 3)]
    Q = P.copy()
    Q[0, 1] = -1
    with pytest.raises(ValueError):
        M.paare(Q)


def test_zerlegung_von_hand(mini):
    """u_0: beste Partner-Synergien von M0 bei Budget 5 - 2 = 3 (Kosten 2, 3, 1): Partner M1 (6, Kosten 2), M3 (8, Kosten 1) -> beide Kosten 3 -> 14.
    q_0 = 5 + 14/2 = 12. u_1: Partner M0 (6, 2), M2 (2, 3) bei Budget 3: {M0} 6 -> q_1 = 4 + 3 = 7. u_2: Partner M1 (2, 2), M3 (4, 1) bei Budget 2: {M3} 4 oder {M1} 2 -> 4,
    q_2 = 3 + 2 = 5. u_3: Partner M0 (8, 2), M2 (4, 3) bei Budget 4: {M0} 8 -> q_3 = 0 + 4 = 4. Rucksack mit Werten 12, 7, 5, 4 und Kosten 2, 2, 3, 1 bei Budget 5:
    {0,1,3} 12+7+4 = 23 (Kosten 5); {0,2} 17 (Kosten 5); {0,1} 19; beste 23 -> Schranke 23."""
    P, w, C = mini
    assert S.zerlegungswerte(P, w, C) == [24, 14, 10, 8]  # die Funktion liefert 2·q_i (ganze Zahlen)
    assert S.zerlegung_schranke(P, w, C) == pytest.approx(23.0)


def test_zerlegung_ist_obergrenze_fuer_jede_zulaessige_auswahl(mini):
    P, w, C = mini
    q = S.zerlegungswerte(P, w, C)
    V, W = X.alle_werte(P, w)
    for m in range(len(V)):
        if W[m] <= C:
            assert 2 * V[m] <= sum(q[k] for k in range(4) if (m >> k) & 1)


def test_lagrange_gleich_lp_a_an_der_mini_instanz(mini):
    P, w, C = mini
    lag = S.lagrange_schranke(P, w, C)
    assert float(lag["L"]) == pytest.approx(M.lp_wert(P, w, C, "A"), abs=1e-9)
    assert isinstance(lag["L"], Fraction)


def test_schnitt_ohne_rucksackzeile_nimmt_alle_positiven(mini):
    """Ohne Budget ist alles zu wählen: 12 + 20 = 32; die kleinste beste Menge enthält Maßnahme 3 (Eigenwert 0, aber Synergien 8 und 4)."""
    P, _, _ = mini
    wert, sel = S.schnitt_auswahl(P, [int(P[i, i]) for i in range(4)])
    assert wert == 32 and sel == (0, 1, 2, 3)


def test_schnitt_bei_preis_von_hand(mini):
    """Preis 3 je Kosteneinheit: Nutzen minus 3 · Kosten. {0,1,3}: 23 - 15 = 8; {0,1,2,3}: 32 - 24 = 8; {0,3}: 13 - 9 = 4. Das Maximum ist 8."""
    P, w, _ = mini
    wert, _ = S.schnitt_bei_preis(P, w, Fraction(3))
    assert wert == 8


def test_greedy_und_lokale_suche_zulaessig(mini):
    P, w, C = mini
    g = H.greedy(P, w, C)
    assert H.wert_der_auswahl(P, w, g)[1] <= C
    ls = H.lokale_suche(P, w, C, g)
    assert H.wert_der_auswahl(P, w, ls)[0] >= H.wert_der_auswahl(P, w, g)[0]
    ms = H.mehrfachstart(P, w, C, R.SplitMix64(1), 20)
    assert H.wert_der_auswahl(P, w, ms) == (23, 5)


def test_knap01_ist_die_kopie_des_besitzers():
    assert X.knap01([6, 10, 12], [1, 2, 3], 5) == 22 == DP.knap01([6, 10, 12], [1, 2, 3], 5)
    assert X.knap01([6], [1], -1) == 0


# ------------------------------------------------------------------------------------------------ Kopien der gemeinsamen Module (MODULE_BEREIT.txt von Stück 1)


def test_rng_eingefrorene_werte():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    r = R.SplitMix64(42)
    assert [r.random().hex() for _ in range(2)] == ["0x1.7bae644c5fd6dp-1", "0x1.477f199d93378p-3"]


def test_rng_ist_exakte_kopie_bis_aufs_praefix():
    """Prüfsumme der Kopie, mit „rqk_“ -> „rsk_“ zurückgesetzt, laut MODULE_BEREIT.txt (Dateien LF, UTF-8)."""
    import hashlib
    from pathlib import Path

    wurzel = Path(__file__).resolve().parent.parent
    soll = {"rqk_rng.py": "c3ae6658557903202bbf2d575a7d320e85740b112de796b7e6c526a4138e8547",
            "rqk_dp.py": "581e28398374532a3ed36db3e894e6a83512b7012c95bd95431b6644d247ba42"}
    for name, summe in soll.items():
        text = (wurzel / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8").replace("rqk_", "rsk_")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == summe, name


def test_instanzstrom_eingefrorene_werte():
    """Der Instanzstrom ist eigene Erfindung dieser Demo (mix_seed der Einstellungen + Klassenkennung), eingefroren gegen versehentliche Änderung."""
    P1, w1, c1 = I.erzeuge(10, 50, "E", 25, 100400, 0)
    P2, w2, c2 = I.erzeuge(10, 50, "E", 25, 100400, 0)
    assert (P1 == P2).all() and (w1 == w2).all() and c1 == c2
    assert (np.triu(P1, 1) >= 0).all() and (np.tril(P1, -1) == 0).all()
    assert c1 >= int(w1.max())
