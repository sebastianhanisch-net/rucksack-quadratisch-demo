"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ------------------------------------------------------------------------------------------------ Zusätzliche Tests dieser Demo (die Vorlage oben bleibt unverändert)
# Presets, Regler der Seitenleiste, Auswahlregler, Experiment 2 (jede Instanz, jeder Preis) und Experiment 4 (Kardinalitätsfall) an ihren Grenzen.

import pytest  # noqa: E402

import rqk_constants as C  # noqa: E402
import rqk_instanzen as I  # noqa: E402


def _ok(at, *was):
    assert not at.exception, (was, [str(e) for e in at.exception])


def test_app_zeigt_titel_und_die_vier_kennzahlen():
    at = _fresh_app()
    assert at.title and len(at.metric) >= 4


def test_default_instanz_zeigt_das_bewiesene_optimum_und_alle_abschnitte():
    at = _fresh_app()
    text = " ".join(m.value for m in at.markdown)
    for abschnitt in ("Experiment 1", "Experiment 2", "Experiment 3", "Experiment 4", "Wo die Annahmen enden", "Kernfrage"):
        assert abschnitt in text or any(abschnitt in h.value for h in at.subheader), abschnitt
    assert [e.label for e in at.expander if "Annahmen" in e.label or "Mathematische" in e.label]
    assert at.metric[0].label.startswith("Optimum")


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_ohne_fehler(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    _ok(at, name)
    p = C.PRESETS[name]
    assert at.session_state["n_slider"] == p["n"] and at.session_state["klasse_select"] == p["klasse"] and at.session_state["seed_input"] == p["seed"]


def test_jeder_regler_der_seitenleiste_an_seinen_grenzen():
    labels = [("slider", s.key) for s in _fresh_app().sidebar.slider] + [("number_input", s.key) for s in _fresh_app().sidebar.number_input]
    assert labels
    for art, key in labels:
        for kante in ("min", "max"):
            at = _fresh_app()
            regler = getattr(at.sidebar, art)(key=key)
            regler.set_value(int(regler.min if kante == "min" else regler.max)).run(timeout=TIMEOUT)
            _ok(at, key, kante)


@pytest.mark.parametrize("art,key,optionen", [("select_slider", "dichte_select", C.DICHTEN), ("selectbox", "klasse_select", I.KLASSEN_APP), ("radio", "tau_radio", C.TAUS)])
def test_jede_option_der_auswahlregler(art, key, optionen):
    for opt in optionen:
        at = _fresh_app()
        getattr(at.sidebar, art)(key=key).set_value(opt).run(timeout=TIMEOUT)
        _ok(at, key, opt)
        assert at.session_state[key] == opt


def test_eigenwert_schalter_und_neue_instanz():
    at = _fresh_app()
    at.sidebar.toggle(key="eigen0_toggle").set_value(True).run(timeout=TIMEOUT)
    _ok(at, "eigen0")
    seed = at.session_state["seed_input"]
    at.sidebar.button[-1].click().run(timeout=TIMEOUT)
    _ok(at, "neue Instanz")
    assert at.session_state["seed_input"] != seed


def test_experiment_2_jede_instanz_und_jeder_preis():
    at = _fresh_app()
    for opt in at.radio(key="lagr_quelle").options:
        at.radio(key="lagr_quelle").set_value(opt).run(timeout=TIMEOUT)
        _ok(at, opt)
        if "Gegenbeispiel" in opt:
            assert any("Synergie −5" in w.value for w in at.warning)
            continue
        for f in C.PREIS_FAKTOREN:
            at.select_slider(key="lagr_faktor").set_value(f).run(timeout=TIMEOUT)
            _ok(at, opt, f)


def test_experiment_4_kardinalitaet_an_den_grenzen():
    at = _fresh_app()
    for n in (4, C.KARDINALITAET_N_MAX):
        at.slider(key="kard_n").set_value(n).run(timeout=TIMEOUT)
        _ok(at, n)
        at.slider(key="kard_k").set_value(at.slider(key="kard_k").max).run(timeout=TIMEOUT)
        _ok(at, n, "k max")
        at.slider(key="kard_k").set_value(2).run(timeout=TIMEOUT)
        _ok(at, n, "k min")
