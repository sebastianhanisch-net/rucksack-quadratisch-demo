"""Die eingefrorenen Rohdaten unter daten/ sind innerlich stimmig und Stichproben rechnen sich mit dem heutigen Code genau gleich neu.

Ganze Läufe mit `python tools/rqk_make_tables.py --check` (rechnet alles neu, einige Sekunden bis eine halbe Minute). Zeiten stehen nur in der Datei zu n = 30, nie hier."""

import numpy as np
import pytest

import rqk_befunde as B
import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S
from rqk_rng import SplitMix64, mix_seed

KOSTEN = B.lade("rqk_messung_kosten")
ZEILEN = B.kosten_zeilen()


def _stichprobe(k=40):
    return [ZEILEN[i] for i in np.linspace(0, len(ZEILEN) - 1, k).astype(int)]


def test_kosten_zeilen_innere_stimmigkeit():
    assert KOSTEN["basis"] == 100400 and len(ZEILEN) == 1408
    for r in ZEILEN:
        assert r["opt"] > 0 and r["opt"] <= r["lpB"] + 1e-6 <= r["lpA"] + 2e-6 and r["opt"] <= r["zb"] + 1e-9
        assert r["C"] >= 1 and r["C"] <= r["sumw"]


@pytest.mark.parametrize("r", _stichprobe(), ids=lambda r: f"{r['klasse']}-{r['n']}-{r['tau']}-{r['d']}-{r['idx']}")
def test_stichprobe_kosten_neu_gerechnet(r):
    basis = KOSTEN["basis"]
    P, w, c = I.erzeuge(r["n"], r["d"], r["klasse"], r["tau"], basis, r["idx"])
    assert c == r["C"] and int(w.sum()) == r["sumw"]
    assert X.aufzaehlung(P, w, c)["opt"] == r["opt"]
    assert M.lp_wert(P, w, c, "A") == pytest.approx(r["lpA"], rel=1e-7)
    assert M.lp_wert(P, w, c, "B") == pytest.approx(r["lpB"], rel=1e-7)
    assert S.zerlegung_schranke(P, w, c) == pytest.approx(r["zb"], rel=1e-9)


def test_heuristik_zeilen_innere_stimmigkeit_und_stichprobe():
    h = B.heuristik_zeilen()
    assert len(h) == 384
    for r in h:
        assert r["greedy"] <= r["lokal"] <= r["opt"] and r["start20"] <= r["opt"]
    r = h[17]
    P, w, c = I.erzeuge(r["n"], r["d"], r["klasse"], r["tau"], B.lade("rqk_messung_heuristik")["basis"], r["idx"])
    assert X.aufzaehlung(P, w, c)["opt"] == r["opt"]
    g = H.greedy(P, w, c)
    assert H.wert_der_auswahl(P, w, g)[0] == r["greedy"]
    assert H.wert_der_auswahl(P, w, H.lokale_suche(P, w, c, g))[0] == r["lokal"]


def test_gross_zeilen_innere_stimmigkeit():
    g = B.gross_zeilen()
    for r in g:
        assert r["ref"] <= r["lpB"] + 1e-6 <= r["lpA"] + 2e-6 and r["ref"] <= r["zb"] + 1e-9
        bew = [r[k] for k, s in (("wertA", r["bewiesen_A"]), ("wertB", r["bewiesen_B"])) if s]
        assert all(b == r["ref"] for b in bew)
        assert r["tA"] <= B.lade("rqk_messung_gross")["limit"] + 5 and r["tB"] <= B.lade("rqk_messung_gross")["limit"] + 5


def test_gross_stichprobe_bewiesener_optimalwert_unabhaengig_nachgerechnet():
    """Eine bewiesene n = 30-Instanz: die Aufzählung geht dort nicht mehr (n > 22); neu gerechnet werden Budget, LP B, Zerlegung und die 20 Zufallsstarts."""
    g = [r for r in B.gross_zeilen() if r["klasse"] == "Z" and r["tau"] == 25 and r["idx"] == 0][0]
    P, w, c = I.erzeuge(30, 100, "Z", 25, B.lade("rqk_messung_gross")["basis"], 0)
    assert c == g["C"]
    assert M.lp_wert(P, w, c, "B") == pytest.approx(g["lpB"], rel=1e-7)
    assert S.zerlegung_schranke(P, w, c) == pytest.approx(g["zb"], rel=1e-9)
    sel = H.mehrfachstart(P, w, c, SplitMix64(mix_seed(B.lade("rqk_messung_gross")["basis"], 25, 0, 7)), 20)
    assert H.wert_der_auswahl(P, w, sel)[0] == g["start20"] <= g["ref"]
