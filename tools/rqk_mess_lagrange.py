"""Messung B2: Lagrange-Schranke gegen LP A, und der Schnitt (Min-Cut) ohne Rucksackzeile gegen die Aufzählung. Erfundene Instanzen, Synergien >= 0.

Lagrange-Schranke L* = min über λ >= 0 von λ·C + max_S [f(S) − λ·w(S)] (inneres Maximum über ALLE Teilmengen aufgezählt, exakt in Brüchen).
Für Synergien >= 0 ist L* = LP-Wert A (Satz, Geoffrion; Stufe G, am Original zu prüfen); hier wird gemessen, ob es so ist.
Raster: n 10, 14 × Z, E, K × τ 25, 50 × Dichte 25, 50, 100 × 3 Instanzen (Basis 100400) = 108 Instanzen; je Instanz drei Preise λ = λ*/2, λ*, 3λ*/2:
der Schnitt (rqk_schranken.schnitt_bei_preis) muss den aufgezählten Wert max_S f(S) − λ·w(S) treffen (324 Prüfungen) und mit der gelieferten Menge erreichen.
Vorab festgelegt: jede Abweichung L* gegen LP A über 1e-9 (relativ) und jede Abweichung Schnitt gegen Aufzählung ist ein Fehler; die Aussage „gleich in k von 108“ nennt k.
Aufruf: python.exe -X utf8 -B tools/rqk_mess_lagrange.py [--check] < /dev/null
"""

import sys
import time
from fractions import Fraction

from rqk_mess_basis import MESS_BASIS, Pruefer, lade, speichere, zeilen_gleich

import rqk_exakt as X
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S

SPALTEN = ["klasse", "n", "tau", "d", "idx", "L", "lpA", "lam", "rel_abw", "schnitt_gleich"]


def aufgezaehlt(P, w, lam: Fraction) -> Fraction:
    """max_S f(S) − λ·w(S) über alle Teilmengen, exakt: (q·f − p·w) ganzzahlig für λ = p/q."""
    V, W = X.alle_werte(P, w)
    return Fraction(int((lam.denominator * V - lam.numerator * W).max()), lam.denominator)


def berechne(log=print):
    pruefer = Pruefer(log)
    zeilen = []
    for n in (10, 14):
        for kl in ("Z", "E", "K"):
            for tau in (25, 50):
                for d in (25, 50, 100):
                    for idx in range(3):
                        P, w, C = I.erzeuge(n, d, kl, tau, MESS_BASIS, idx)
                        lag = S.lagrange_schranke(P, w, C)
                        a = M.lp_wert(P, w, C, "A")
                        rel = abs(float(lag["L"]) - a) / max(1.0, a)
                        gleich = 0
                        for faktor in (Fraction(1, 2), Fraction(1), Fraction(3, 2)):
                            lam = lag["lam"] * faktor
                            wert, auswahl = S.schnitt_bei_preis(P, w, lam)
                            ref = aufgezaehlt(P, w, lam)
                            v, k = X.wert_gewicht(P, w, auswahl)
                            ok = wert == ref and v - lam * k == wert
                            gleich += ok
                            pruefer.pruefe(ok, f"Schnitt gegen Aufzählung {kl} {n} {tau} {d} {idx} λ-Faktor {faktor}: {wert} gegen {ref}")
                        pruefer.pruefe(rel <= 1e-9, f"Lagrange {float(lag['L'])} gegen LP A {a}: {kl} {n} {tau} {d} {idx}")
                        zeilen.append([kl, n, tau, d, idx, float(lag["L"]), a, float(lag["lam"]), rel, gleich])
    return {"basis": MESS_BASIS, "spalten": SPALTEN, "zeilen": zeilen}, pruefer


def main():
    t0 = time.perf_counter()
    daten, pruefer = berechne()
    if "--check" in sys.argv:
        pruefer.pruefe(zeilen_gleich(lade("rqk_messung_lagrange")["zeilen"], daten["zeilen"]), "daten/rqk_messung_lagrange.json weicht von der Neuberechnung ab")
        print(f"{pruefer.fertig()} ({time.perf_counter() - t0:.0f} s)")
        sys.exit(1 if pruefer.fehler else 0)
    gleich_a = sum(z[8] <= 1e-9 for z in daten["zeilen"])
    schnitt = sum(z[9] for z in daten["zeilen"])
    text = [f"rqk_mess_lagrange: {len(daten['zeilen'])} Instanzen, Basis {MESS_BASIS}, Rechenzeit {time.perf_counter() - t0:.0f} s",
            f"Lagrange-Schranke gleich LP A (relative Abweichung <= 1e-9) in {gleich_a} von {len(daten['zeilen'])} Instanzen; größte relative Abweichung "
            f"{max(z[8] for z in daten['zeilen']):.2e}",
            f"Schnitt gleich Aufzählung (und mit der gelieferten Menge erreicht) in {schnitt} von {3 * len(daten['zeilen'])} Preisen", pruefer.fertig()]
    print("\n".join(text))
    speichere("rqk_messung_lagrange", daten, text)


if __name__ == "__main__":
    main()
