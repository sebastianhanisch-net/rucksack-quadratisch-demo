"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; jedes Preset zeigt, was sein Titel sagt (Abstimm-Seeds 9000 bis 9019)."""

import json
from collections import Counter
from pathlib import Path

import pytest

import rqk_constants as C
import rqk_evaluation as EV
import rqk_presets as P

DATEN = Path(__file__).resolve().parent.parent / "daten" / "rqk_voreinstellungen.json"


def test_every_preset_has_help_expectation_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(C.PRESET_ERWARTUNG)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_control_bounds():
    for preset in C.PRESETS.values():
        assert C.N_MIN <= preset["n"] <= C.N_MAX and preset["dichte"] in C.DICHTEN and preset["tau"] in C.TAUS
        assert preset["klasse"] in ("Z", "E", "N", "K", "G", "KP") and 0 <= preset["seed"] <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS))
    assert EV.Settings(**C.PRESETS[erstes]) == EV.Settings(n=C.DEFAULT_N, dichte=C.DEFAULT_DICHTE, klasse=C.DEFAULT_KLASSE, tau=C.DEFAULT_TAU, eigen0=False, seed=C.DEFAULT_SEED)


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_abstimm_seeds_getrennt_von_den_mess_seeds():
    assert min(C.ABSTIMM_SEEDS) == 9000 and max(C.ABSTIMM_SEEDS) < 100000 and len(C.ABSTIMM_SEEDS) == 20


def _kategorie(art, a):
    if art == "form":
        return EV.kategorie_form(a.opt, a.luecke_a, a.luecke_b)
    if art == "zerlegung":
        return EV.kategorie_zerlegung(a.opt, a.luecke_b, a.luecke_z)
    h = EV.heuristik_ergebnis(a)
    return EV.kategorie_heuristik(a.opt, h["greedy"], h["lokal"], h["start20"])


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_was_sein_titel_sagt_in_mindestens_11_von_20_seeds(name):
    art, erwartet = C.PRESET_ERWARTUNG[name]
    p = C.PRESETS[name]
    zaehl = Counter()
    for seed in C.ABSTIMM_SEEDS:
        a = EV.analyse(EV.Settings(p["n"], p["dichte"], p["klasse"], p["tau"], p["eigen0"], seed))
        zaehl[_kategorie(art, a)] += 1
    assert zaehl[erwartet] >= 11, dict(zaehl)
    # der Seed des Presets ist der kleinste Abstimm-Seed mit der erwarteten Kategorie
    erster = next(s for s in C.ABSTIMM_SEEDS
                  if _kategorie(art, EV.analyse(EV.Settings(p["n"], p["dichte"], p["klasse"], p["tau"], p["eigen0"], s))) == erwartet)
    assert p["seed"] == erster


def test_gegenlage_hilfetext_nennt_die_zaehlung_der_abstimm_seeds_und_der_messdaten():
    """„liefern hier dieselbe Schranke“ gilt nicht allgemein: Hilfetext nennt 18 von 20 Abstimm-Seeds und die Messdaten (Z, Dichte 25 %)."""
    import rqk_befunde as B

    name = "Gegenlage: Standardform genügt"
    z = json.loads(DATEN.read_text(encoding="utf-8"))[name]["zaehlung"]
    s = B.klassen_statistik(B.kosten_zeilen(), "Z", d=25)
    h = C.PRESET_HELP[name]
    assert f"in {z['A und B gleich']} von 20 Zufalls-Seeds" in h and f"in den anderen {z['kein klarer Unterschied']} kein klarer Unterschied" in h
    assert f"in {s['gleich']} von {s['m']} Instanzen" in h and "hier dieselbe Schranke" in h


def test_gespeicherte_voreinstellungen_passen_zu_den_presets():
    """daten/rqk_voreinstellungen.json (tools/rqk_preset_seeds.py): Titel-Kategorie, Zählung und Seed stimmen mit den Presets überein."""
    d = json.loads(DATEN.read_text(encoding="utf-8"))
    assert set(d) == set(C.PRESETS)
    for name, z in d.items():
        art, erwartet = C.PRESET_ERWARTUNG[name]
        assert (z["art"], z["erwartet"], z["seed"]) == (art, erwartet, C.PRESETS[name]["seed"])
        assert sum(z["zaehlung"].values()) == 20 and z["zaehlung"].get(erwartet, 0) >= 11
