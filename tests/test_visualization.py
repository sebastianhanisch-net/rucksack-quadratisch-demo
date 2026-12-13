"""Figuren: jede Baufunktion liefert eine Figur mit festen Achsen (fixedrange) und den erwarteten Daten; kein Streamlit nötig."""

import numpy as np

import rqk_befunde as B
import rqk_evaluation as EV
import rqk_schranken as S
import rqk_visualization as V


def _fest(fig):
    for achse in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        assert achse.fixedrange is True


def test_instanz_zeigt_haken_nur_bei_der_auswahl(mini):
    P, w, _ = mini
    fig = V.build_instanz(P, w, [0, 1, 3])
    _fest(fig)
    assert list(fig.data[0].x) == ["M1 ✓", "M2 ✓", "M3", "M4 ✓"]
    assert list(fig.data[1].x) == [2, 2, 3, 1]


def test_luecken_balken_in_prozent():
    fig = V.build_luecken(100, {"Standardform A": 150.0, "Verstärkt B": 110.0})
    _fest(fig)
    assert list(fig.data[0].y) == [50.0, 10.0]
    assert list(V.build_luecken(0, {"A": 5.0}).data[0].y) == [0.0]


def test_karte_und_dosis():
    z = B.kosten_zeilen()
    karte = B.karte(z, 25)
    fig = V.build_karte(karte, list(B.KARTE_KLASSEN), B.DICHTEN)
    _fest(fig)
    assert np.array(fig.data[0].z).shape == (len(B.KARTE_KLASSEN), len(B.DICHTEN))
    st = {k: B.klassen_statistik(z, k) for k in ("E", "Z")}
    fig = V.build_dosis(["E", "Z"], [st["E"]["D"], st["Z"]["D"]], [st["E"]["se"], st["Z"]["se"]], markiert=("E",))
    _fest(fig)
    assert fig.data[0].marker.color[0] != fig.data[0].marker.color[1]


def test_lagrange_kurve_hat_ihr_minimum_bei_lambda_stern(mini):
    P, w, c = mini
    lag = S.lagrange_schranke(P, w, c)
    lams = np.linspace(0.0, 2 * float(lag["lam"]) + 1.0, 60)
    phi = S.lagrange_kurve(lag["huelle"], c, lams)
    fig = V.build_lagrange(lams, phi, float(lag["lam"]), float(lag["L"]), 23, 24.0)
    _fest(fig)
    assert min(phi) >= float(lag["L"]) - 1e-9


def test_werte_balken_enthalten_das_optimum():
    fig = V.build_werte(23, {"Greedy": 20, "Lokale Suche": 22})
    _fest(fig)
    assert list(fig.data[0].x)[-1] == "Optimum" and list(fig.data[0].y)[-1] == 23


def test_analyse_der_standardeinstellung_hat_geordnete_schranken():
    a = EV.analyse(EV.Settings())
    assert EV.pruefe_ergebnis(a) == []
