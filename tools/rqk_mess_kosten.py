"""Messung B1: Wie hängt die LP-Lücke der Standardform A gegenüber der verstärkten Form B von der Kostenstruktur ab? (erfundene Instanzen)

Raster: 11 Kostenklassen (Z, E, N, U3, U6, K, G, KP, K0, K15, K25) × τ 25, 50 × Dichte 25, 50, 75, 100 × n 10, 20 × 8 Instanzen (Mess-Seed-Basis 100400)
= 1408 Instanzen. Je Instanz: bewiesenes Optimum (Aufzählung aller 2^n Auswahlen, unabhängig vom Modell), LP-Wert A und B (scipy linprog, HiGHS),
Zerlegungsschranke ZB01, Streuung der Kosten (cvw) und des Verhältnisses Wert je Kosten (cvr). Lücke = (Schranke − Optimum) ÷ Optimum;
D = Lücke A − Lücke B in Prozentpunkten (gepaart je Instanz). Das Optimum 0 kommt vor (dünne Instanzen): solche Instanzen bleiben in den Rohdaten,
zählen aber in keiner Lücke (Nenner 0).

VOR DEM LAUF FESTGELEGTE ENTSCHEIDUNGSREGELN (Auswertung in rqk_befunde.py; erwartet ist, was der Plan nennt; Abweichungen werden berichtet, nicht angepasst)
  R1  Je Klasse (n = 10 und 20 gepoolt, 128 Instanzen) Mittel von D: ab 20 „wie E“, bis 10 „wie Z“, dazwischen „dazwischen“.
      Erwartung: E, N, U3, K wie E; Z, G wie Z; U6 dazwischen.
  R2  Dosis E → N → U3 → U6 → Z: das Mittel von D steigt in keinem Schritt um mehr als 2 Standardfehler (der kleineren Gruppe), sonst „nicht monoton“.
  R3  Spearman-Rang von D mit cvw (Streuung der Kosten) und mit cvr (Streuung von Wert je Kosten) über alle Instanzen der sieben Klassen
      E, N, U3, U6, Z, K, G; der größere Betrag erklärt besser, bei weniger als 0,10 Unterschied „unentschieden“.
  R4  Eingriff: K gegen KP (gleiche Paarwerte, gleiche Kostenverteilung, Kopplung zerstört), gepaart je Instanz. Ist D(KP) <= 10 und die Differenz
      D(K) − D(KP) mindestens 2 Standardfehler, so zählt die Kopplung; ist D(KP) >= 20, so genügt die Verteilung allein; sonst „gemischt“.
  R5  Satz, kein Befund: LP B <= LP A und Optimum <= LP B <= LP A in jeder Instanz; jede Verletzung ist ein Fehler.
  R6  Rauschdosis K0, K, K15, K25: Mittel von D steigt mit dem Rauschen in keinem Schritt um mehr als 2 Standardfehler.
Aufruf: python.exe -X utf8 -B tools/rqk_mess_kosten.py [--check] < /dev/null
"""

import sys
import time

from rqk_mess_basis import MESS_BASIS, Pruefer, lade, speichere, zeilen_gleich

import numpy as np
from scipy.optimize import linprog

import rqk_exakt as X
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S

KLASSEN = I.KLASSEN_MESSUNG
TAUS = (25, 50)
DICHTEN = (25, 50, 75, 100)
NS = (10, 20)
JE_ZELLE = 8
SPALTEN = ["klasse", "n", "tau", "d", "idx", "C", "sumw", "paare", "opt", "lpA", "lpB", "zb", "cvw", "cvr"]


def cv(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std() / x.mean()) if x.mean() > 0 else float("nan")


def berechne(log=print):
    pruefer = Pruefer(log)
    zeilen = []
    doppel = 0
    for n in NS:
        for kl in KLASSEN:
            for tau in TAUS:
                for d in DICHTEN:
                    for idx in range(JE_ZELLE):
                        P, w, C = I.erzeuge(n, d, kl, tau, MESS_BASIS, idx)
                        auf = X.aufzaehlung(P, w, C)
                        a, b = M.lp_wert(P, w, C, "A"), M.lp_wert(P, w, C, "B")
                        zb = S.zerlegung_schranke(P, w, C)
                        # Prüfer aus der Definition: die gelieferte beste Auswahl neu rechnen
                        wert, kosten = X.wert_gewicht(P, w, auf["auswahl"])
                        pruefer.pruefe(wert == auf["opt"] and kosten <= C, f"Aufzählung {kl} {n} {tau} {d} {idx}: Auswahl gibt {wert}/{kosten} statt {auf['opt']}/{C}")
                        pruefer.pruefe(auf["opt"] <= b + 1e-6 and b <= a + 1e-6, f"Reihenfolge Optimum <= B <= A: {kl} {n} {tau} {d} {idx}")
                        pruefer.pruefe(auf["opt"] <= zb + 1e-9, f"Optimum <= Zerlegung: {kl} {n} {tau} {d} {idx}")
                        if doppel < 24 and n == 10:  # zweiter Rechenweg des LP: Simplex gegen Innere Punkte
                            doppel += 1
                            for art, v in (("A", a), ("B", b)):
                                c, A, rhs = M.baue_lp(P, w, C, art)
                                r2 = linprog(-c, A_ub=A, b_ub=rhs, bounds=(0, 1), method="highs-ipm")
                                pruefer.pruefe(abs(-r2.fun - v) <= 1e-6 * max(1.0, v), f"LP {art}: Simplex {v} gegen Innere Punkte {-r2.fun}")
                        v_je = I.nutzen_je_massnahme(P).astype(float)
                        zeilen.append([kl, n, tau, d, idx, int(C), int(w.sum()), int(np.count_nonzero(np.triu(P, 1))), auf["opt"], a, b, zb,
                                       round(cv(w), 6), round(cv(v_je / w), 6)])
    return {"basis": MESS_BASIS, "spalten": SPALTEN, "zeilen": zeilen}, pruefer


def main():
    t0 = time.perf_counter()
    text = []

    def log(s=""):
        text.append(s)
        print(s, flush=True)

    daten, pruefer = berechne(log)
    if "--check" in sys.argv:
        alt = lade("rqk_messung_kosten")
        ok = alt["basis"] == daten["basis"] and alt["spalten"] == daten["spalten"] and zeilen_gleich(alt["zeilen"], daten["zeilen"])
        pruefer.pruefe(ok, "daten/rqk_messung_kosten.json weicht von der Neuberechnung ab")
        print(f"{pruefer.fertig()} (Neuberechnung von {len(daten['zeilen'])} Instanzen, {time.perf_counter() - t0:.0f} s)")
        sys.exit(1 if pruefer.fehler else 0)
    import rqk_befunde as B

    log(f"rqk_mess_kosten: {len(daten['zeilen'])} Instanzen, Basis {MESS_BASIS}, Rechenzeit {time.perf_counter() - t0:.0f} s")
    text += B.kosten_bericht(daten)
    log(pruefer.fertig())
    speichere("rqk_messung_kosten", daten, text)


if __name__ == "__main__":
    main()
