"""Messung B5: Greedy, lokale Suche und 20 Zufallsstarts gegen das bewiesene Optimum (Aufzählung), erfundene Instanzen.

Raster: Klassen Z, E, K × τ 25, 50 × Dichte 25, 50, 75, 100 × n 10, 20 × 8 Instanzen (Basis 100400) = 384 Instanzen, dieselben wie in rqk_mess_kosten.py.
Lücke einer Heuristik = (Optimum − Wert) ÷ Optimum in Prozent; „trifft das Optimum“ = Wert gleich Optimum. Jeder Wert wird aus der gelieferten
Auswahl neu gerechnet (rqk_exakt.wert_gewicht) und muss zulässig sein; der Mehrfachstart bekommt den Zufalls-Seed mix_seed(100400, n, d, tau, idx, 7).
Vorab festgelegt (R1): Wert <= Optimum und Kosten <= Budget in jeder Instanz, sonst Fehler. Keine Erwartung zur Rangfolge: sie wird berichtet.
Aufruf: python.exe -X utf8 -B tools/rqk_mess_heuristik.py [--check] < /dev/null
"""

import sys
import time

from rqk_mess_basis import MESS_BASIS, Pruefer, lade, speichere, zeilen_gleich

import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
from rqk_rng import SplitMix64, mix_seed

KLASSEN = ("Z", "E", "K")
SPALTEN = ["klasse", "n", "tau", "d", "idx", "opt", "greedy", "lokal", "start20"]


def berechne(log=print):
    pruefer = Pruefer(log)
    zeilen = []
    for n in (10, 20):
        for kl in KLASSEN:
            for tau in (25, 50):
                for d in (25, 50, 75, 100):
                    for idx in range(8):
                        P, w, C = I.erzeuge(n, d, kl, tau, MESS_BASIS, idx)
                        opt = X.aufzaehlung(P, w, C)["opt"]
                        g = H.greedy(P, w, C)
                        ls = H.lokale_suche(P, w, C, g)
                        ms = H.mehrfachstart(P, w, C, SplitMix64(mix_seed(MESS_BASIS, n, d, tau, idx, 7)), 20)
                        werte = []
                        for name, S in (("greedy", g), ("lokal", ls), ("start20", ms)):
                            v, k = H.wert_der_auswahl(P, w, S)
                            pruefer.pruefe(v <= opt and k <= C, f"{name} {kl} {n} {tau} {d} {idx}: Wert {v} Kosten {k} Optimum {opt} Budget {C}")
                            werte.append(v)
                        pruefer.pruefe(werte[1] >= werte[0], f"lokale Suche nicht schlechter als Greedy: {kl} {n} {tau} {d} {idx}")
                        zeilen.append([kl, n, tau, d, idx, opt] + werte)
    return {"basis": MESS_BASIS, "spalten": SPALTEN, "zeilen": zeilen}, pruefer


def main():
    t0 = time.perf_counter()
    daten, pruefer = berechne()
    if "--check" in sys.argv:
        pruefer.pruefe(zeilen_gleich(lade("rqk_messung_heuristik")["zeilen"], daten["zeilen"]), "daten/rqk_messung_heuristik.json weicht von der Neuberechnung ab")
        print(f"{pruefer.fertig()} (Neuberechnung von {len(daten['zeilen'])} Instanzen, {time.perf_counter() - t0:.0f} s)")
        sys.exit(1 if pruefer.fehler else 0)
    import rqk_befunde as B

    text = [f"rqk_mess_heuristik: {len(daten['zeilen'])} Instanzen, Basis {MESS_BASIS}, Rechenzeit {time.perf_counter() - t0:.0f} s"] + B.heuristik_bericht(daten) + [pruefer.fertig()]
    print("\n".join(text))
    speichere("rqk_messung_heuristik", daten, text)


if __name__ == "__main__":
    main()
