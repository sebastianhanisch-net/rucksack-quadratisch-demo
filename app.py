"""Quadratischer Rucksack mit Synergien: wann braucht die Linearisierung eine Verstärkung? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

n erfundene Maßnahmen mit Eigenwerten und Synergien (Zusatznutzen nur, wenn beide gewählt sind) und ein Budget. Die Demo vergleicht zwei Linearisierungen
(Standardform A, verstärkte Form B), die Lagrange-Schranke, den Schnitt (Min-Cut) ohne Rucksackzeile, eine selbst gebaute Zerlegungsschranke und
einfache Heuristiken, an erfundenen Instanzen mit bewiesenem Optimum (Aufzählung, n <= 20).

Lauffähig mit: streamlit run app.py
"""

from fractions import Fraction

import numpy as np
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import rqk_befunde as B
import rqk_constants as C
import rqk_evaluation as EV
import rqk_exakt as X
import rqk_instanzen as I
import rqk_modell as MO
import rqk_schranken as S
import rqk_visualization as V
from rqk_layout import dunkles_design, kopf_css
from rqk_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Quadratischer Rucksack mit Synergien – Sebastian Hanisch", layout="wide")


def komma(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


@st.cache_data(show_spinner=False)
def _analyse(settings):
    return EV.analyse(settings)


@st.cache_data(show_spinner=False)
def _heuristik(settings):
    return EV.heuristik_ergebnis(EV.analyse(settings))


@st.cache_data(show_spinner=False)
def _lagrange(P, w, budget):
    return S.lagrange_schranke(P, w, budget)


@st.cache_data(show_spinner=False)
def _kosten_zeilen():
    return B.kosten_zeilen()


@st.cache_data(show_spinner=False)
def _kardinalitaet(n, k):
    return EV.kardinalitaet(n, k)


Z = _kosten_zeilen()
ST = {kl: B.klassen_statistik(Z, kl) for kl in ("Z", "E", "N", "U3", "U6", "K", "G", "KP")}
EING = B.eingriff(Z)
SPEARMAN = B.spearman_d(Z, ["E", "N", "U3", "U6", "Z", "K", "G"])
GROSS = B.gross_zeilen()
HEUR = B.heuristik_zeilen()
LAG = B.lagrange_statistik()
ZER = {n: B.zerlegung_zaehlung(Z, n=n) for n in (10, 20)}
ZER_T = {t: B.zerlegung_zaehlung(Z, n=10, tau=t) for t in (25, 50)}
D_E_BIS_K = sorted(ST[k]["D"] for k in ("E", "N", "K"))

st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Quadratischer Rucksack mit Synergien: wann braucht die Linearisierung eine Verstärkung?")

st.markdown(
    f"""
Aus **n Maßnahmen** (alle erfunden) soll bei einem **Budget** die Auswahl mit dem größten Nutzen getroffen werden. Jede Maßnahme hat einen **Eigenwert**; dazu kommt eine
**Synergie** für jedes Paar, aber nur, wenn beide gewählt sind. Weil Paare zählen, ist die Aufgabe schwer. Üblich ist eine **Linearisierung**: Für jedes Paar kommt eine
neue Variable dazu, die „beide gewählt“ anzeigt. Rechnet man ohne die Ganzzahligkeit („LP-Relaxation“), erhält man eine **Obergrenze** für den Nutzen; sie liegt umso näher am
echten Optimum, je besser die Linearisierung ist.

**Die übliche Linearisierung (Standardform A) überschätzt den erreichbaren Nutzen im Mittel stark, wenn die Kosten gleich oder fast gleich sind oder mit dem Nutzen der Maßnahme
wachsen, vor allem bei dichten Synergien; die verstärkte Form (B) nimmt davon im Mittel einen großen Teil weg. In {ST['E']['m']} erfundenen Instanzen je Klasse (10 und 20 Maßnahmen, nur Synergien ab 0; Mittel über Dichten und Budgets) liegt die
Lücke von A im Mittel {komma(D_E_BIS_K[0], 0)} bis {komma(D_E_BIS_K[-1], 0)} Prozentpunkte über der von B. Bei unabhängig zufälligen Kosten 1 bis 50 sind es nur
{komma(ST['Z']['D'])} ± {komma(ST['Z']['se'])}, bei mit dem Nutzen fallenden Kosten {komma(ST['G']['D'])} ± {komma(ST['G']['se'])}: dort bringt die verstärkte Form im Mittel nur wenig (die Lücke von A bleibt bei {komma(ST['Z']['gA'])} bzw. {komma(ST['G']['gA'])} %). Warum es so ist, ist
nicht geklärt (weder die Streuung der Kosten noch ihre Kopplung an den Nutzen erklärt es allein). „B ist nie schwächer als A“ folgt aus dem Aufbau (B enthält alle Zeilen von A),
keine Messung. Eine einfache zweite Schranke (Zerlegung je Maßnahme) war bei 10 Maßnahmen in {ZER[10]['besser']} von {ZER[10]['m']} Instanzen der Klassen Z, E, K enger als B, bei 20 in
{ZER[20]['besser']} von {ZER[20]['m']}.**

Weiter unten: die Abschnitte **🔬 Experiment 1** bis **🔬 Experiment 4**, **🚧 Wo die Annahmen enden** und die Expander **⚠️ Annahmen, Grenzen und bekannte Probleme** und
**📐 Mathematische Formulierung**. Alle Instanzen sind erfunden; das Optimum ist bei n ≤ 20 durch Aufzählung aller Auswahlen bewiesen.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/paarbonus-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Aus mehreren Maßnahmen soll bei begrenztem Budget die beste Auswahl getroffen werden. Jede Maßnahme hat einen eigenen Nutzen, und jedes Paar bringt einen Zusatznutzen, aber nur, wenn beide gewählt sind.

Um eine Obergrenze für den möglichen Nutzen zu rechnen, ersetzt man das „beide gewählt“ durch eine Zahl je Paar und erlaubt Teilwahlen. Diese übliche Rechnung kann den Nutzen überschätzen. Eine Zusatzregel je Maßnahme macht die Obergrenze genauer.

Die Demo zeigt, wie viel die Zusatzregel bei erfundenen Aufgaben bringt. Das ist je nach Art der Kosten sehr verschieden. Warum, ist nicht geklärt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/paarbonus-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktionieren die beiden Formen", expanded=True):
    st.markdown(
        """
1. **Standardform A:** Für jedes Paar (i, j) mit Synergie steht eine Variable y_ij für „beide gewählt“. Sie darf höchstens so groß sein wie jede der beiden
   Auswahlvariablen (y_ij ≤ x_i und y_ij ≤ x_j); dazu kommt die Rucksackzeile (Summe der Kosten ≤ Budget). Lässt man x und y Bruchzahlen sein, liefert das eine **Obergrenze**.
2. **Verstärkte Form B:** A plus je Maßnahme i eine Zeile: Die Kosten aller Partner, mit denen i tatsächlich zusammen gewählt ist, dürfen zusammen höchstens das Budget
   abzüglich der Kosten von i betragen (Summe w_j · y_ij ≤ (Budget − w_i) · x_i). Für ganzzahlige Auswahlen ändert das nichts, für Bruchzahlen sperrt es Lösungen. B ist deshalb
   nie weiter vom Optimum entfernt als A.
3. **Lücke:** (Obergrenze − Optimum) ÷ Optimum in Prozent. **D** = Lücke A − Lücke B in Prozentpunkten (wie viel B gegenüber A abzieht).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz (erfunden)**")
    n = st.slider("Maßnahmen n", *bounds("n_slider"), key="n_slider", help="Wie viele Maßnahmen zur Wahl stehen. Bis 20 ist das Optimum durch Aufzählung aller Auswahlen bewiesen.")
    dichte = st.select_slider("Dichte (%)", options=C.DICHTEN, key="dichte_select",
                              help="Anteil der Paare und Eigenwerte, die ungleich 0 sind (Werte gleichverteilt 1 bis 100). Gemessen sind 25, 50, 75 und 100 %.")
    klasse = st.selectbox("Kostenklasse", I.KLASSEN_APP, key="klasse_select", format_func=lambda k: I.KLASSEN_TEXT[k],
                          help="Wie die Kosten der Maßnahmen entstehen. KP hat dieselben Paarwerte und dieselbe Kostenverteilung wie K, aber die Kosten sind zufällig auf die Maßnahmen verteilt.")
    tau = st.radio("Budget (% der Kostensumme)", C.TAUS, key="tau_radio", horizontal=True, help="Das Budget ist dieser Anteil der Kostensumme, mindestens die größten Einzelkosten.")
    eigen0 = st.toggle("Alle Eigenwerte auf 0", key="eigen0_toggle", help="Dann bringen nur Paare Nutzen (Falle für Greedy, Experiment 4).")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)

sync_query_params({"n_slider": int(n), "dichte_select": int(dichte), "klasse_select": klasse, "tau_radio": int(tau), "eigen0_toggle": bool(eigen0), "seed_input": int(seed)})

settings = EV.Settings(int(n), int(dichte), klasse, int(tau), bool(eigen0), int(seed))
with st.spinner("Rechne Aufzählung und beide LP …"):
    a = _analyse(settings)
for f in EV.pruefe_ergebnis(a):
    st.error(f"Prüfer: {f}")

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
kosten_gew = X.wert_gewicht(a.P, a.w, a.auswahl)[1]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Optimum (bewiesen)", f"{a.opt}", delta=f"{len(a.auswahl)} Maßnahmen, Kosten {kosten_gew} von {a.budget}", delta_color="off")
m2.metric("Standardform A (Obergrenze)", komma(a.lp_a), delta=f"{a.lp_a - a.opt:+.1f} über dem Optimum".replace(".", ","), delta_color="inverse")
m3.metric("Verstärkte Form B (Obergrenze)", komma(a.lp_b), delta=f"{a.lp_b - a.opt:+.1f} über dem Optimum".replace(".", ","), delta_color="inverse")
m4.metric("Zerlegung je Maßnahme", komma(a.zb), delta=f"{a.zb - a.opt:+.1f} über dem Optimum".replace(".", ","), delta_color="inverse")
if a.anzahl_beste > 1:
    st.caption(f"Es gibt {a.anzahl_beste} gleich gute beste Auswahlen; gezeigt ist die mit dem kleinsten Index.")
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(V.build_instanz(a.P, a.w, a.auswahl), width="stretch", key="main_instanz")
    st.caption("Links: Eigenwerte (Diagonale) und Synergien der erfundenen Instanz; Maßnahmen mit Häkchen sind in der besten Auswahl. Rechts: ihre Kosten.")
with c2:
    st.plotly_chart(V.build_luecken(a.opt, {"Standardform A": a.lp_a, "Verstärkt B": a.lp_b}), width="stretch", key="main_luecken")
    st.caption("Lücke = (Obergrenze − Optimum) ÷ Optimum. Je kleiner, desto besser die Linearisierung.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie weit liegt die Standardform über dem Optimum, und was ändert die verstärkte Form?")
kind, text = EV.verdict_form(a.opt, a.luecke_a, a.luecke_b)
getattr(st, kind)(text)
st.caption("Verdikt für DIESE Instanz (ein Zufalls-Seed ist ein Einzelfall). Rauschregel: Unterschiede unter 2 Prozentpunkten gelten als „kein klarer Unterschied“. Die Messung über viele Instanzen steht in Experiment 1.")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wovon hängt die Schwäche der Standardform ab?")
st.caption(
    f"Eingefrorene Messung: {len(Z)} erfundene Instanzen (Kostenklassen × Budget 25 und 50 % × Dichte 25 bis 100 % × n = 10 und 20, je Zelle 8 Instanzen, Mess-Seeds ab "
    f"{B.lade('rqk_messung_kosten')['basis']}). Jede Instanz mit bewiesenem Optimum. D = Lücke A − Lücke B in Prozentpunkten, gepaart je Instanz, Mittel ± Standardfehler."
)
karte = B.karte(Z, int(tau))
st.plotly_chart(V.build_karte(karte, list(B.KARTE_KLASSEN), B.DICHTEN), width="stretch", key="exp1_karte")
st.caption(f"Karte bei Budget {int(tau)} % (Seitenleiste): je Zelle das Mittel von D und „B besser in k von m“ Instanzen (n = 10 und 20 zusammen). Zellen mit wenigen Instanzen nie einzeln als Regel lesen.")
zelle = karte[(klasse, int(dichte))]
st.info(f"Karte für die Einstellung der Seitenleiste (Klasse {klasse}, Dichte {int(dichte)} %, Budget {int(tau)} %, n = 10 und 20 gepoolt): mittleres D "
        f"{komma(zelle['D'])} Prozentpunkte, B besser als A in {zelle['besser']} von {zelle['m']} Instanzen, A gleich B in {zelle['gleich']}.")

reihe = ["E", "N", "U3", "U6", "Z", "K", "KP", "G"]
st.plotly_chart(V.build_dosis(reihe, [ST[k]["D"] for k in reihe], [ST[k]["se"] for k in reihe], markiert=("K", "KP")), width="stretch", key="exp1_dosis")
st.caption(
    "Mittel von D je Kostenklasse (alle Dichten und beide Budgets, n = 10 und 20; je Klasse 128 Instanzen). E: alle Kosten 10; N: 9 bis 11; U3: 7 bis 13; U6: 4 bis 16; "
    "Z: 1 bis 50 unabhängig vom Nutzen; K: Kosten wachsen mit dem Nutzen; KP: Kosten von K zufällig neu verteilt; G: Kosten fallen mit dem Nutzen. Rote Balken: die Klassen des Eingriffs."
)
dosis_ok = B.dosis_monoton(ST, ["E", "N", "U3", "U6", "Z"])
st.success(
    f"Von E über N, U3 und U6 bis Z sinkt das Mittel von D ({komma(ST['E']['D'])}, {komma(ST['N']['D'])}, {komma(ST['U3']['D'])}, {komma(ST['U6']['D'])}, {komma(ST['Z']['D'])}): "
    + ("von Schritt zu Schritt, ohne dass ein Anstieg über 2 Standardfehler vorkommt (E gegen N ist nicht unterscheidbar). " if dosis_ok else "nicht in jedem Schritt. ")
    + f"In der Reihe E bis Z (Kosten unabhängig vom Nutzen): je ähnlicher die Kosten, desto größer der Gewinn von B. Klasse K (Kosten wachsen mit dem Nutzen) liegt bei {komma(ST['K']['D'])}, Klasse G (Kosten fallen mit dem Nutzen) bei {komma(ST['G']['D'])}."
)
st.markdown(
    f"**Warum? Nicht isoliert.** Die Streuung der Kosten allein erklärt es nicht: Klasse K hat eine Streuung (Standardabweichung ÷ Mittel) von {komma(ST['K']['cvw'], 2)}, zwischen U3 "
    f"({komma(ST['U3']['cvw'], 2)}, D {komma(ST['U3']['D'])}) und U6 ({komma(ST['U6']['cvw'], 2)}, D {komma(ST['U6']['D'])}), und doch ist D = {komma(ST['K']['D'])}. "
    f"**Eingriff:** KP hat dieselben Paarwerte und dieselbe Kostenverteilung wie K, nur sind die Kosten zufällig auf die Maßnahmen verteilt (gepaart je Instanz, m = {EING['m']}): D fällt von "
    f"{komma(EING['D_a'])} auf {komma(EING['D_b'])}, Differenz {komma(EING['diff'])} ± {komma(EING['se'])} Prozentpunkte. Also zählt die Kopplung der Kosten an den Nutzen und die "
    f"Kostenverteilung; welcher Anteil woher kommt, ist nicht getrennt. Die Rangkorrelation (Spearman) von D mit der Streuung der Kosten ist {komma(SPEARMAN['cvw'], 2)}, mit der Streuung von "
    f"„Nutzen je Kosten“ {komma(SPEARMAN['cvr'], 2)} ({SPEARMAN['m']} Instanzen der sieben Klassen E, N, U3, U6, Z, K, G): eine Korrelation, kein Beleg für eine Ursache."
)

with st.expander("Größere Instanzen und Löser (n = 30, eingefroren)"):
    st.markdown(
        f"Je Klasse und Budget 3 erfundene Instanzen mit n = 30 und Dichte 100 % (Mess-Seeds ab {B.lade('rqk_messung_gross')['basis']}). Beide Formen als ganzzahliges Modell mit HiGHS, "
        f"**gleiches Zeitlimit {B.lade('rqk_messung_gross')['limit']:.0f} s** je Form; „bewiesen“ heißt Status Optimum. Die Zeiten sind Hinweise auf einem belasteten Rechner, keine Messgröße."
    )
    zeilen_tab = []
    for kl in ("Z", "E", "K"):
        for t in (25, 50):
            s = B.gross_statistik(GROSS, kl, t)
            zeilen_tab.append({"Klasse": kl, "Budget %": t, "Instanzen": s["m"], "A bewiesen": s["A"], "B bewiesen": s["B"], "Verdikt": s["verdikt"],
                               "ohne Beweis (Lücke dann Obergrenze)": s["unbewiesen"]})
    st.dataframe(zeilen_tab, hide_index=True, width="stretch")
    st.caption("Regel vorab: ab 2 Instanzen Unterschied „B löst mehr“ bzw. „A löst mehr“, sonst „kein klarer Unterschied“. Bei Instanzen ohne Beweis ist die Referenz die beste gefundene Lösung. Die Zahl bewiesener Instanzen gilt für diesen Rechner und das gewählte Limit; der Löserstatus hängt von Rechner und Last ab.")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Rucksackzeile in die Zielfunktion – Lagrange und Schnitt (Min-Cut)")
st.markdown(
    "Statt die Rucksackzeile als Bedingung zu führen, gibt man jeder Kosteneinheit einen **Preis λ** und zieht ihn vom Nutzen ab. Für jeden Preis kann man die beste Auswahl "
    "**ohne Budget** bestimmen; bei nichtnegativen Synergien ist das ein **Min-Cut** (kleinster Schnitt in einem Netzwerk). Die **Lagrange-Schranke** φ(λ) = λ · Budget + bester Wert ohne Budget bei Preis λ "
    "ist für jedes λ ≥ 0 eine Obergrenze; ihr Minimum λ* ist die beste solche Schranke."
)
GEGEN = "Gegenbeispiel: negative Synergie"
quellen = ["Instanz der Seitenleiste", *C.HANDBEISPIEL_KOSTEN, GEGEN]
quelle = st.radio("Instanz", quellen, key="lagr_quelle", horizontal=True)
if quelle == GEGEN:
    PN = np.array(C.GEGENBEISPIEL_P, dtype=np.int64)
    wN = np.ones(3, dtype=np.int64)
    best = X.aufzaehlung(PN, wN, 3)["opt"]
    ohne_strafe = int(S.schnitt_auswahl(np.where(PN > 0, PN, 0), [int(PN[0, 0]), int(PN[1, 1]), int(PN[2, 2])])[0])
    g1, g2, g3 = st.columns(3)
    g1.metric("Beste Auswahl (Aufzählung, ohne Budget)", best)
    g2.metric("Schnittmodell ohne die Strafe", ohne_strafe, delta=f"{ohne_strafe - best:+d} gegen das Optimum", delta_color="inverse")
    g3.metric("Beide Maßnahmen zusammen", X.wert_gewicht(PN, wN, [0, 1])[0])
    st.warning(
        "Zwei Maßnahmen mit Eigenwert 3 und **Synergie −5**: Beide zusammen bringen 3 + 3 − 5 = 1, die beste Auswahl ist eine allein (3). Das Schnittmodell kennt nur Synergien ab 0 und "
        "meldet 6. Auch die Linearisierung ist mit negativen Synergien ungültig: y_ij würde auf 0 fallen, um die Strafe zu sparen. Alle Aussagen dieser Demo gelten nur für Synergien ab 0."
    )
else:
    if quelle == "Instanz der Seitenleiste":
        P, w, budget, opt_l, lp_a_l, lp_b_l = a.P, a.w, a.budget, a.opt, a.lp_a, a.lp_b
    else:
        wv, budget = C.HANDBEISPIEL_KOSTEN[quelle]
        P, w = np.array(C.HANDBEISPIEL_P, dtype=np.int64), np.array(wv, dtype=np.int64)
        opt_l = X.aufzaehlung(P, w, budget)["opt"]
        lp_a_l, lp_b_l = MO.lp_wert(P, w, budget, "A"), MO.lp_wert(P, w, budget, "B")
    with st.spinner("Rechne die Lagrange-Kurve …"):
        lag = _lagrange(P, w, budget)
    lam_stern = lag["lam"]
    lams = np.linspace(0.0, max(2.0 * float(lam_stern), 1.0), C.PREIS_SCHRITTE)
    phi = S.lagrange_kurve(lag["huelle"], budget, lams)
    st.plotly_chart(V.build_lagrange(lams, phi, float(lam_stern), float(lag["L"]), opt_l, lp_b_l), width="stretch", key="exp2_kurve")
    kind, text = EV.verdict_lagrange(float(lag["L"]), lp_a_l, float(lam_stern))
    getattr(st, kind)(text)
    if lam_stern == 0:
        st.info("Das Budget ist hier nicht bindend (λ* = 0): der Schnitt wählt alle Maßnahmen mit Nutzen.")
    faktor = st.select_slider("Preis λ als Vielfaches von λ*", options=C.PREIS_FAKTOREN, value=1.0, key="lagr_faktor",
                              format_func=lambda f: f"{komma(f, 2)} · λ*")
    lam = lam_stern * Fraction(faktor).limit_denominator(100)
    wert_cut, sel = S.schnitt_bei_preis(P, w, lam)
    f_sel, k_sel = X.wert_gewicht(P, w, sel)
    st.markdown(
        f"**Schnitt bei λ = {komma(float(lam), 3)}:** wählt {len(sel)} Maßnahmen ({', '.join(f'M{i + 1}' for i in sel) or 'keine'}), Nutzen {f_sel}, Kosten {k_sel} "
        f"(Budget {budget}), Nutzen minus Preis × Kosten = {komma(float(wert_cut), 2)}. Das Budget {'wird eingehalten' if k_sel <= budget else 'wird überschritten'}: Der Schnitt kennt es nicht."
    )
    lo, hi = lag["gewichte_beste"]
    st.caption(
        f"Bei λ* gibt es gleich gute Auswahlen ohne Budget mit Kosten von {lo} bis {hi}; das Budget {budget} liegt dazwischen"
        + (" (oder genau darauf)" if budget in (lo, hi) else "")
        + ". Die LP-Lösung mischt solche Auswahlen. Fachbegriffe: Lagrange-Relaxation, Min-Cut (Picard 1976, als Quelle nur über die README von projektauswahl-demo bekannt)."
    )
    st.info(f"Gemessen (eingefroren): Die Lagrange-Schranke war gleich dem LP-Wert der Standardform in {LAG['gleich']} von {LAG['m']} erfundenen Instanzen (n = 10 und 14, Synergien ≥ 0). "
            "Das ist ein Satz (Geoffrion; Quelle nur als Name bekannt, am Original zu prüfen), die Messung prüft nur die Rechnung.")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Benannte Falle – „Eine selbstgebaute Schranke hilft“")
st.markdown(
    "Eine **zweite Schranke** ganz anderer Bauart: Für jede Maßnahme i bestimmt man den besten Nutzen ihrer Partner bei dem Budget abzüglich der Kosten von i (ein kleiner Rucksack je Maßnahme) "
    "und verteilt die Hälfte davon auf i; dann löst man den Rucksack mit diesen neuen Werten. Das ist eine **eigene Vereinfachung**, kein Verfahren aus der Literatur."
)
st.plotly_chart(V.build_luecken(a.opt, {"Standardform A": a.lp_a, "Verstärkt B": a.lp_b, "Zerlegung": a.zb}), width="stretch", key="exp3_luecken")
kind, text = EV.verdict_zerlegung(a.opt, a.luecke_b, a.luecke_z)
getattr(st, kind)(text)
st.markdown(
    f"**Gemessen (Z, E, K; alle Dichten und Budgets; Zerlegung enger als B, strikt):** n = 10 in {ZER[10]['besser']} von {ZER[10]['m']} Instanzen, n = 20 in {ZER[20]['besser']} von {ZER[20]['m']}. "
    f"Mit der Rauschregel (ab 2 Prozentpunkten) ist sie bei n = 10 in {ZER[10]['klar_besser']} und bei n = 20 in {ZER[20]['klar_besser']} klar enger, in {ZER[10]['klar_schlechter']} bzw. "
    f"{ZER[20]['klar_schlechter']} klar weiter. Bei n = 30 (Dichte 100 %, {len(GROSS)} Instanzen, Referenz beste gefundene Lösung) war sie in "
    f"{sum(r['gZ'] < r['gB'] - 1e-9 for r in GROSS)} von {len(GROSS)} enger als B."
)
st.caption(f"In dieser Messung hilft die Zerlegung fast nur bei 10 Maßnahmen und Budget 25 % (n = 10: bei Budget 25 % in {ZER_T[25]['besser']} von {ZER_T[25]['m']}, bei Budget 50 % in {ZER_T[50]['besser']} von {ZER_T[50]['m']} Instanzen der Klassen Z, E, K); "
           "warum, ist nicht untersucht. Bei den Presets „Zerlegungsschranke“ der Seitenleiste ist beides zu sehen.")

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Heuristiken und der Kardinalitätsfall")
tab_h, tab_k = st.tabs(["Heuristiken", "Kardinalitätsfall"])
with tab_h:
    h = _heuristik(settings)
    st.plotly_chart(V.build_werte(a.opt, {"Greedy": h["greedy"], "Lokale Suche": h["lokal"], "20 Zufallsstarts": h["start20"]}), width="stretch", key="exp4_heur")
    kind, text = EV.verdict_heuristik(a.opt, h["greedy"], h["lokal"], h["start20"])
    getattr(st, kind)(text)
    st.markdown(
        "**Greedy:** wiederholt die Maßnahme mit dem größten Zuwachs je Kosteneinheit, solange der Zuwachs über 0 liegt. **Lokale Suche:** ab der Greedy-Auswahl der beste Zug aus Hinzufügen, "
        "Entfernen oder Tauschen, solange er den Nutzen erhöht. **20 Zufallsstarts:** lokale Suche aus 20 zufälligen zulässigen Auswahlen, die beste zählt."
    )
    rows_h = []
    for kl in ("Z", "E", "K"):
        s = B.heuristik_statistik(HEUR, kl)
        rows_h.append({"Klasse": kl, "Instanzen": s["m"], "Lücke Greedy %": round(s["greedy"], 2), "Lücke lokale Suche %": round(s["lokal"], 2), "Lücke 20 Starts %": round(s["start20"], 2),
                       "trifft Optimum: Greedy": s["trifft_greedy"], "lokale Suche": s["trifft_lokal"], "20 Starts": s["trifft_start20"]})
    st.dataframe(rows_h, hide_index=True, width="stretch")
    st.caption("Eingefroren: dieselben Instanzen wie in Experiment 1, nur die Klassen Z, E, K (n = 10 und 20, alle Dichten und Budgets); Lücke = (Optimum − Wert) ÷ Optimum.")
with tab_k:
    st.markdown("Vollständiger Graph, alle Eigenwerte 0, alle Synergien und Kosten 1, Budget k: jede Auswahl von k Maßnahmen ist gleich gut.")
    ck1, ck2 = st.columns(2)
    nk = ck1.slider("Maßnahmen n", 4, C.KARDINALITAET_N_MAX, 10, key="kard_n")
    kk = ck2.slider("Auswahl k", 2, max(2, nk - 1), min(5, max(2, nk - 1)), key="kard_k") if nk > 3 else 2
    kard = _kardinalitaet(int(nk), int(kk))
    kind, text = EV.verdict_kardinalitaet(int(nk), int(kk), kard["opt"], kard["lp_a"], kard["lp_b"])
    getattr(st, kind)(text)
    st.caption("Exakt für den vollständigen Graphen mit Einheitswerten und Einheitskosten: Standardform (n − 1)·k ÷ 2, verstärkte Form k·(k − 1) ÷ 2 = Optimum. Bei anderen Instanzen ist die Lücke eine Messung (Experiment 1), keine Formel.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Synergien sind nichtnegativ** | Die Linearisierung ist ungültig (y fällt auf 0, um die Strafe zu sparen), „Standardform = Lagrange-Schranke“ und „ohne Rucksackzeile ein Min-Cut“ gelten nicht mehr; Gegenbeispiel in Experiment 2. | – (Max-Cut-Verfahren mit negativen Gewichten wären ein eigenes Thema) |
| **Instanzen sind klein (n ≤ 20 live, 30 eingefroren)** | Aussagen über größere Instanzen sind nicht gemessen; bei n = 30 ist das Optimum nicht immer bewiesen (dann sind Lücken Obergrenzen). | – |
| **Kosten sind ganze Zahlen, ein Budget** | Mehrere Budgetzeilen sind ein anderes Problem (mehrdimensionaler Rucksack). | Stück „Mehrdimensional“ der Reihe |
| **Erfundene Instanzen mit gleichverteilten Werten 1 bis 100** | Echte Instanzen (Struktur, Graphen) können sich anders verhalten. | – |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen.** Alle Instanzen sind erfunden und künstlich erzeugt (Eigenwerte und Synergien gleichverteilt 1 bis 100 mit der gewählten Dichte; Kosten nach der Klasse). Alle Synergien sind
nichtnegativ. Die Zufallsquelle ist ein eigener Generator (SplitMix64), gleiche Zufalls-Seeds geben auf jeder Plattform dieselbe Instanz.

**Grenzen.** Messungen: n = 10 und 20 (je Zelle 8 Instanzen), n = 30 nur mit {len(GROSS)} Instanzen bei Dichte 100 %; Budget nur 25 und 50 %. Kostenklasse K ist eine Kopplungsform
(Kosten ≈ 50 · Nutzen ÷ größter Nutzen ± 5), eigene Erfindung dieser Demo; andere Kopplungen sind nicht gemessen. Die Ursache des Kosteneffekts ist nicht isoliert. Die Zerlegungsschranke ist
eine eigene Vereinfachung. Die Voreinstellungen sind nach der Messung gewählt (Zellen, die erst nach einem ersten Lauf gesucht wurden, stehen in der README).

**Bekannte Probleme und Unsicherheiten.** Zeiten (Solver, Live-Rechnung) hängen vom Rechner ab und sind Hinweise, nie Messgrößen. Bei den n = 30-Instanzen ohne Beweis ist die Referenz die beste
gefundene Lösung (die Lücken sind Obergrenzen). Nicht mit echtem Mausklick im Browser getestet: Hover und Zoom der Diagramme. Literatur (Gallo, Hammer und Simeone 1980; Billionnet und Calmels 1996;
Geoffrion; Picard 1976; Caprara, Pisinger und Toth 1999; Pisinger 2007) ist nur als Name aus Kurzfassungen und Suchtreffern bekannt und am Original zu prüfen.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/paarbonus-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Maßnahmen mit Eigenwerten $p_{ii} \ge 0$, Synergien $p_{ij} \ge 0$ für $i < j$, Kosten $w_i$ und ein Budget $C$; gesucht ist die Auswahl mit dem größten Nutzen.

| Symbol | Bedeutung |
|---|---|
| $x_i$ | 1, wenn Maßnahme $i$ gewählt ist, sonst 0 |
| $y_{ij}$ | ersetzt $x_i x_j$ (beide gewählt), nur für Paare mit $p_{ij} > 0$ |
| $p_{ii}$, $p_{ij}$ | Eigenwert, Synergie |
| $w_i$, $C$ | Kosten, Budget |
| $f(x)$ | Nutzen der Auswahl $x$ |
| $S$ | Menge der gewählten Maßnahmen |
| $\lambda$ | Preis je Kosteneinheit (Experiment 2) |
| $\varphi(\lambda)$, $L^*$ | Lagrange-Schranke beim Preis $\lambda$ und ihr Minimum |
| $u_i$, $q_i$ | Hilfsgrößen der Zerlegungsschranke (Experiment 3) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/paarbonus-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Maßnahmen mit Eigenwerten $p_{ii} \ge 0$, Synergien $p_{ij} \ge 0$ für $i < j$, Kosten $w_i$ und ein Budget $C$; gesucht ist die Auswahl mit dem größten Nutzen.

| Symbol | Bedeutung |
|---|---|
| $x_i$ | 1, wenn Maßnahme $i$ gewählt ist, sonst 0 |
| $y_{ij}$ | ersetzt $x_i x_j$ (beide gewählt), nur für Paare mit $p_{ij} > 0$ |
| $p_{ii}$, $p_{ij}$ | Eigenwert, Synergie |
| $w_i$, $C$ | Kosten, Budget |
| $\lambda$ | Preis je Kosteneinheit (Experiment 2) |
| $u_i$, $q_i$ | Hilfsgrößen der Zerlegungsschranke (Experiment 3) |

**Problem (quadratischer Rucksack).**

$$\max \; f(x) = \sum_{i} p_{ii}\, x_i + \sum_{i<j} p_{ij}\, x_i x_j$$

$$\text{u. d. N.} \quad \sum_i w_i x_i \le C, \qquad x \in \{0,1\}^n$$

**Standardform A (Linearisierung).**

$$\max \; \sum_i p_{ii}\, x_i + \sum_{i<j} p_{ij}\, y_{ij}$$

$$y_{ij} \le x_i, \quad y_{ij} \le x_j \quad (p_{ij} > 0), \qquad \sum_i w_i x_i \le C, \qquad 0 \le x, y \le 1 \;\text{ (LP-Relaxation)}$$

**Verstärkte Form B** (üblich nach Billionnet und Calmels 1996, am Original zu prüfen): A plus für jede Maßnahme $i$

$$\sum_{j \ne i} w_j\, y_{ij} \le (C - w_i)\, x_i$$

Diese Zeile gilt für jede zulässige ganzzahlige Auswahl: Ist $x_i = 1$, so passen die anderen gewählten Maßnahmen in das Budget $C - w_i$. B enthält alle Zeilen von A, also ist der LP-Wert von B höchstens der von A (ein Satz).

**Lagrange-Schranke.** Für $\lambda \ge 0$ gilt für jede zulässige Auswahl $S$ mit $w(S) \le C$: $f(S) \le \varphi(\lambda)$ mit

$$\varphi(\lambda) = \lambda\, C + \max_{S}\,\bigl[\, f(S) - \lambda\, w(S) \,\bigr], \qquad L^* = \min_{\lambda \ge 0} \varphi(\lambda)$$

Das innere Maximum über alle Mengen $S$ ohne Budget ist für $p_{ij} \ge 0$ ein Schnitt-Problem (Picard 1976). Für $p_{ij} \ge 0$ ist $L^*$ gleich dem LP-Wert der Standardform A (Geoffrion; Quelle nur als Name bekannt).

**Zerlegungsschranke je Maßnahme** (eigene Vereinfachung).

$$u_i = \max\Bigl\{ \sum_{j \ne i} p_{ij}\, x_j \;:\; \sum_{j \ne i} w_j x_j \le C - w_i,\; x \in \{0,1\}^{n-1} \Bigr\}, \qquad q_i = p_{ii} + \tfrac{1}{2}\, u_i$$

$$f(x) \le \sum_i q_i\, x_i \quad\Rightarrow\quad f(x) \le \max\Bigl\{ \sum_i q_i\, x_i \;:\; \sum_i w_i x_i \le C,\; x \in \{0,1\}^n \Bigr\}$$

Der Beweis steht im Kopf von `rqk_schranken.zerlegung_schranke`; die Tests prüfen die Kette $f(S) \le \sum_{i \in S} q_i \le$ Schranke für jede zulässige Auswahl der Handbeispiele.

**Modellgrenze.** Die Formeln sind vollständig für nichtnegative Synergien; mit negativen Synergien ist die Linearisierung ungültig (Experiment 2).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
