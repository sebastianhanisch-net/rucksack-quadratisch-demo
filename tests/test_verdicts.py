"""Verdikte: jede Kategorie, ihre Schwellen (Rauschregel 2 Prozentpunkte) und die Form (Art, Text) für getattr(st, Art)(Text)."""

import pytest

import rqk_evaluation as EV

ARTEN = {"success", "info", "warning", "error"}


def test_form_alle_kategorien():
    assert EV.kategorie_form(0, 0, 0) == "undefiniert"
    assert EV.kategorie_form(100, 1.5, 0.5) == "beide fast exakt"
    assert EV.kategorie_form(100, 10.0, 10.0) == "A und B gleich"
    assert EV.kategorie_form(100, 10.0, 8.5) == "kein klarer Unterschied"
    assert EV.kategorie_form(100, 40.0, 10.0) == "B schließt einen Teil"


def test_form_schwelle_genau_zwei_prozentpunkte():
    assert EV.kategorie_form(100, 10.0, 8.01) == "kein klarer Unterschied"
    assert EV.kategorie_form(100, 10.0, 8.0) == "B schließt einen Teil"
    assert EV.kategorie_form(100, 2.0, 1.0) == "kein klarer Unterschied"  # beide mindestens 2 % -> nicht „fast exakt“


def test_form_text_nennt_zaehler_und_nenner():
    kind, text = EV.verdict_form(100, 40.0, 10.0)
    assert kind == "success" and "75 %" in text and "30,0 Prozentpunkte" in text and "40,0 %" in text


def test_zerlegung_kategorien_und_schwelle():
    assert EV.kategorie_zerlegung(0, 1, 1) == "undefiniert"
    assert EV.kategorie_zerlegung(100, 12.0, 10.0) == "Zerlegung besser"
    assert EV.kategorie_zerlegung(100, 12.0, 10.5) == "kein klarer Unterschied"
    assert EV.kategorie_zerlegung(100, 10.0, 12.0) == "B besser"
    assert EV.verdict_zerlegung(100, 10.0, 12.0)[0] == "warning"
    assert EV.verdict_zerlegung(100, 12.0, 10.0)[0] == "success"


def test_heuristik_kategorien():
    assert EV.kategorie_heuristik(0, 0, 0, 0) == "undefiniert"
    assert EV.kategorie_heuristik(50, 0, 0, 40) == "Greedy bleibt bei 0"
    assert EV.kategorie_heuristik(50, 30, 40, 50) == "Start trifft das Optimum"
    assert EV.kategorie_heuristik(50, 30, 40, 49) == "Start verfehlt das Optimum"
    assert EV.verdict_heuristik(50, 0, 0, 40)[0] == "warning"
    assert "bewiesenes Optimum 50" in EV.verdict_heuristik(50, 30, 40, 50)[1]


def test_lagrange_verdikt():
    assert EV.verdict_lagrange(339 / 7, 339 / 7, 113 / 7)[0] == "success"
    assert EV.verdict_lagrange(40.0, 41.0, 1.0)[0] == "error"


def test_kardinalitaet_text_enthaelt_die_luecke_von_a():
    kind, text = EV.verdict_kardinalitaet(8, 4, 6, 14.0, 6.0)
    assert kind == "info" and "133 %" in text  # (8 - 4) / (4 - 1) = 1,333


@pytest.mark.parametrize("args", [(100, 40.0, 10.0), (100, 10.0, 10.0), (100, 1.0, 0.5), (100, 10.0, 9.0), (0, 0, 0)])
def test_jedes_verdikt_hat_gueltige_art_und_text(args):
    kind, text = EV.verdict_form(*args)
    assert kind in ARTEN and text.strip()


def test_zahlenformat_deutsch():
    assert EV.zahl(3.14159, 2) == "3,14" and EV.prozent(12.34) == "12,3 %"
