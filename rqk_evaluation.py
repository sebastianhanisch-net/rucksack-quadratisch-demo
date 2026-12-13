"""Auswertung: Einstellungen, Analyse einer Instanz und alle Verdikte (reine Funktionen: (Art, Text) für getattr(st, Art)(Text)).

Lücke = (Schranke − Optimum) ÷ Optimum in Prozent. n <= 20: das Optimum ist bewiesen (Aufzählung aller Auswahlen), nie ein Löserstatus.
Rauschregel: Unterschiede unter 2 Prozentpunkten gelten als „kein klarer Unterschied“."""

from dataclasses import dataclass, field

import numpy as np

import rqk_constants as C
import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S
from rqk_befunde import RAUSCHEN_PP, luecke
from rqk_rng import SplitMix64, mix_seed


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    dichte: int = C.DEFAULT_DICHTE
    klasse: str = C.DEFAULT_KLASSE
    tau: int = C.DEFAULT_TAU
    eigen0: bool = False
    seed: int = C.DEFAULT_SEED


@dataclass
class Analysis:
    settings: Settings
    P: np.ndarray = field(repr=False)
    w: np.ndarray = field(repr=False)
    budget: int
    opt: int
    auswahl: list
    anzahl_beste: int
    lp_a: float
    lp_b: float
    zb: float
    luecke_a: float
    luecke_b: float
    luecke_z: float


def instanz(s: Settings):
    """(P, w, C) der Einstellungen; der Zufalls-Seed der Oberfläche ist die Basis des Zufallsstroms (Index 0)."""
    return I.erzeuge(s.n, s.dichte, s.klasse, s.tau, s.seed, 0, s.eigen0)


def analyse(s: Settings) -> Analysis:
    P, w, budget = instanz(s)
    auf = X.aufzaehlung(P, w, budget)
    a, b = M.lp_wert(P, w, budget, "A"), M.lp_wert(P, w, budget, "B")
    zb = S.zerlegung_schranke(P, w, budget)
    return Analysis(s, P, w, budget, auf["opt"], auf["auswahl"], auf["anzahl"], a, b, zb,
                    luecke(a, auf["opt"]), luecke(b, auf["opt"]), luecke(zb, auf["opt"]))


def pruefe_ergebnis(a: Analysis) -> list[str]:
    """Prüfer aus der Definition (läuft auch in der App): Zielwert und Kosten der Auswahl neu gerechnet, Ordnung der Schranken. Leere Liste = in Ordnung."""
    fehler = []
    wert, kosten = X.wert_gewicht(a.P, a.w, a.auswahl)
    if wert != a.opt:
        fehler.append(f"Zielwert der Auswahl {wert} statt {a.opt}")
    if kosten > a.budget:
        fehler.append(f"Kosten {kosten} über dem Budget {a.budget}")
    if not a.opt <= a.lp_b + 1e-6 <= a.lp_a + 2e-6:
        fehler.append("Ordnung Optimum <= LP B <= LP A verletzt")
    if a.opt > a.zb + 1e-9:
        fehler.append("Optimum über der Zerlegungsschranke")
    return fehler


# ------------------------------------------------------------------------------------------------ Verdikte


def zahl(x: float, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float) -> str:
    return f"{x:.1f}".replace(".", ",") + " %"


def kategorie_form(opt: float, g_a: float, g_b: float) -> str:
    """Kategorie des Verdikts A gegen B (die Reihenfolge der Prüfungen ist die Vorabregel)."""
    if opt <= 0:
        return "undefiniert"
    if g_a < RAUSCHEN_PP and g_b < RAUSCHEN_PP:
        return "beide fast exakt"
    if abs(g_a - g_b) < 1e-6:
        return "A und B gleich"
    if g_a - g_b < RAUSCHEN_PP:
        return "kein klarer Unterschied"
    return "B schließt einen Teil"


def verdict_form(opt: float, g_a: float, g_b: float) -> tuple[str, str]:
    """Standardform A gegen verstärkte Form B an EINER Instanz (Lücken in Prozent, Referenz = bewiesenes Optimum)."""
    kat = kategorie_form(opt, g_a, g_b)
    if kat == "undefiniert":
        return "warning", "Das Optimum ist 0: die Lücke ist nicht definiert (Nenner 0). Mit mehr Dichte oder anderen Einstellungen eine Instanz mit Nutzen erzeugen."
    if kat == "beide fast exakt":
        return "info", f"Beide Formen sind fast exakt: Lücke A {prozent(g_a)}, Lücke B {prozent(g_b)} (beide unter {RAUSCHEN_PP:.0f} Prozentpunkten)."
    if kat == "A und B gleich":
        return "info", f"A und B gleich: beide Schranken liegen {prozent(g_a)} über dem Optimum. Die zusätzlichen Zeilen von B ändern hier nichts."
    if kat == "kein klarer Unterschied":
        return "info", (f"Kein klarer Unterschied: Lücke A {prozent(g_a)}, Lücke B {prozent(g_b)}; der Unterschied von {zahl(g_a - g_b)} Prozentpunkten "
                        f"liegt unter der Rauschgrenze von {RAUSCHEN_PP:.0f} Prozentpunkten.")
    anteil = 100.0 * (g_a - g_b) / g_a
    return "success", (f"B schließt {anteil:.0f} % der Lücke von A (Zähler: Lücke A minus Lücke B = {zahl(g_a - g_b)} Prozentpunkte; Nenner: Lücke A = {prozent(g_a)}). "
                       f"Lücke A {prozent(g_a)}, Lücke B {prozent(g_b)}, jeweils über dem bewiesenen Optimum dieser Instanz.")


def kategorie_zerlegung(opt: float, g_b: float, g_z: float) -> str:
    if opt <= 0:
        return "undefiniert"
    if g_b - g_z >= RAUSCHEN_PP:
        return "Zerlegung besser"
    if g_z - g_b >= RAUSCHEN_PP:
        return "B besser"
    return "kein klarer Unterschied"


def verdict_zerlegung(opt: float, g_b: float, g_z: float) -> tuple[str, str]:
    """Zerlegungsschranke ZB gegen verstärkte Form B an EINER Instanz: ab 2 Prozentpunkten „besser“ bzw. „schlechter“."""
    kat = kategorie_zerlegung(opt, g_b, g_z)
    if kat == "undefiniert":
        return "warning", "Das Optimum ist 0: die Lücke ist nicht definiert."
    if kat == "Zerlegung besser":
        return "success", f"Die Zerlegungsschranke ist hier besser als B: Lücke {prozent(g_z)} gegen {prozent(g_b)}."
    if kat == "B besser":
        return "warning", f"Die Zerlegungsschranke ist hier schlechter als B: Lücke {prozent(g_z)} gegen {prozent(g_b)}."
    return "info", f"Kein klarer Unterschied: Lücke der Zerlegung {prozent(g_z)}, Lücke von B {prozent(g_b)} (Unterschied unter {RAUSCHEN_PP:.0f} Prozentpunkten)."


def kategorie_heuristik(opt: int, greedy: int, lokal: int, start: int) -> str:
    if opt <= 0:
        return "undefiniert"
    if greedy == 0:
        return "Greedy bleibt bei 0"
    return "Start trifft das Optimum" if start == opt else "Start verfehlt das Optimum"


def verdict_heuristik(opt: int, greedy: int, lokal: int, start: int) -> tuple[str, str]:
    """Greedy, lokale Suche und 20 Zufallsstarts gegen das bewiesene Optimum dieser Instanz."""
    kat = kategorie_heuristik(opt, greedy, lokal, start)
    if kat == "undefiniert":
        return "warning", "Das Optimum ist 0: es gibt nichts zu finden."
    teile = f"Greedy {greedy}, lokale Suche {lokal}, 20 Zufallsstarts {start}; bewiesenes Optimum {opt}"
    if kat == "Greedy bleibt bei 0":
        return "warning", f"Greedy bleibt bei 0: keine einzelne Maßnahme bringt allein Nutzen, also fängt das Verfahren nie an ({teile})."
    if kat == "Start trifft das Optimum":
        return "success", f"Die 20 Zufallsstarts treffen das Optimum ({teile})."
    return "info", f"Die 20 Zufallsstarts treffen das Optimum nicht ({teile})."


def verdict_lagrange(lag_wert: float, lp_a: float, lam: float) -> tuple[str, str]:
    """Lagrange-Schranke gegen LP-Wert A einer Instanz mit Synergien >= 0."""
    if abs(lag_wert - lp_a) <= 1e-9 * max(1.0, lp_a):
        return "success", (f"Das Minimum der Kurve liegt bei λ* = {zahl(lam, 4)} mit dem Wert {zahl(lag_wert, 2)}: gleich dem LP-Wert der Standardform ({zahl(lp_a, 2)}). "
                           "Die Rucksackzeile in die Zielfunktion zu nehmen, ergibt dieselbe Schranke wie die Standardform.")
    return "error", f"Lagrange-Schranke {zahl(lag_wert, 4)} und LP-Wert A {zahl(lp_a, 4)} unterscheiden sich: das darf bei Synergien >= 0 nicht vorkommen."


def verdict_kardinalitaet(n: int, k: int, opt: int, lp_a: float, lp_b: float) -> tuple[str, str]:
    """Vollständiger Graph mit Einheitswerten und Einheitskosten, k von n: A = (n−1)·k/2, B = k·(k−1)/2 = Optimum."""
    return "info", (f"Bei {k} von {n} Maßnahmen ist das Optimum {opt} (jede Auswahl von {k} Maßnahmen ist gleich gut). Standardform: {zahl(lp_a)}, "
                    f"verstärkte Form: {zahl(lp_b)}. Die Lücke von A ist (n − k) ÷ (k − 1) = {zahl(100.0 * (n - k) / (k - 1), 0)} % des Optimums.")


# ------------------------------------------------------------------------------------------------ Hilfen der Ansichten


def heuristik_ergebnis(a: Analysis) -> dict:
    """Greedy, lokale Suche ab Greedy und 20 Zufallsstarts (Zufalls-Seed aus den Einstellungen) mit Werten aus dem Prüfer."""
    g = H.greedy(a.P, a.w, a.budget)
    ls = H.lokale_suche(a.P, a.w, a.budget, g)
    s = a.settings
    ms = H.mehrfachstart(a.P, a.w, a.budget, SplitMix64(mix_seed(s.seed, s.n, s.dichte, s.tau, 7)), 20)
    return {"greedy": H.wert_der_auswahl(a.P, a.w, g)[0], "lokal": H.wert_der_auswahl(a.P, a.w, ls)[0], "start20": H.wert_der_auswahl(a.P, a.w, ms)[0]}


def kardinalitaet(n: int, k: int) -> dict:
    """Vollständiger Graph, alle Werte und Kosten 1, Budget k: LP A, LP B und Optimum (Aufzählung bis n = 20, sonst die Formel k(k−1)/2)."""
    P = np.triu(np.ones((n, n), dtype=np.int64), 1)
    w = np.ones(n, dtype=np.int64)
    opt = X.aufzaehlung(P, w, k)["opt"] if n <= X.AUFZAEHLUNG_N_MAX else k * (k - 1) // 2
    return {"opt": opt, "lp_a": M.lp_wert(P, w, k, "A"), "lp_b": M.lp_wert(P, w, k, "B")}
