"""Messung B4: Standardform A gegen verstärkte Form B als ganzzahliges Modell (HiGHS über scipy.optimize.milp, relative Lücke 0) bei GLEICHEM Zeitlimit.

Raster (erfundene Instanzen, Basis 100430): n = 30, Dichte 100 %, τ 25 und 50 % × Klassen Z, E, K × 3 Instanzen = 18 Instanzen; jede Form mit 20 s Limit
(Wanduhr, belasteter Rechner: die Zeiten sind Hinweise, nie Testwerte). „Bewiesen“ heißt scipy-Status 0 (Optimum, relative Lücke 0), nichts sonst.
Jeder Zielwert wird aus der gelieferten Auswahl neu gerechnet (rqk_exakt.wert_gewicht). Referenz einer Instanz = beste gefundene Lösung aller Wege
(A, B, 20 Zufallsstarts); bewiesen nur, wenn A oder B Status 0 meldet; sonst ist die Lücke eine Obergrenze (Untergrenze der Referenz).
Zweiter Weg für bewiesene Werte: CP-SAT (ein Worker, 15 s) bei höchstens 6 bewiesenen Instanzen: gleicher Wert oder „offen“, nie ein Widerspruch.
Vorab festgelegte Regel (je Klasse, 6 Instanzen): „B löst mehr“ bzw. „A löst mehr“, wenn sich die Zahl der bewiesenen Instanzen um mindestens 2 von 6 unterscheidet,
sonst „kein klarer Unterschied“. Erwartung des Plans (anderes Raster, n = 30, τ 50 %): Z kein Unterschied, E B löst mehr, K kein Unterschied (beide offen).
Aufruf: python.exe -X utf8 -B tools/rqk_mess_gross.py < /dev/null   (Hintergrund; kein --check: Zeiten und Beweise sind plattformabhängig)
"""

import time

from rqk_mess_basis import Pruefer, loese_cpsat, loese_milp, speichere

import rqk_exakt as X
import rqk_heuristik as H
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S
from rqk_rng import SplitMix64, mix_seed

BASIS = 100430
LIMIT = 20.0
SPALTEN = ["klasse", "n", "tau", "d", "idx", "C", "stA", "stB", "wertA", "wertB", "tA", "tB", "lpA", "lpB", "zb", "start20", "cpsat"]


def berechne(log=print):
    pruefer = Pruefer(log)
    zeilen = []
    cp_versuche = 0
    for tau in (25, 50):
        for kl in ("Z", "E", "K"):
            for idx in range(3):
                P, w, C = I.erzeuge(30, 100, kl, tau, BASIS, idx)
                werte, status, zeit = {}, {}, {}
                for art in ("A", "B"):
                    st, x, obj, dt = loese_milp(P, w, C, art, LIMIT)
                    status[art], zeit[art] = st, round(dt, 2)
                    if x is None:
                        werte[art] = -1
                    else:
                        v, k = X.wert_gewicht(P, w, x)
                        pruefer.pruefe(k <= C, f"{art} {kl} {tau} {idx}: Auswahl über dem Budget")
                        pruefer.pruefe(st != "optimal" or abs(v - obj) < 1e-6 * max(1.0, v), f"{art} {kl} {tau} {idx}: Löserwert {obj} gegen neu gerechnet {v}")
                        werte[art] = v
                lpa, lpb = M.lp_wert(P, w, C, "A"), M.lp_wert(P, w, C, "B")
                zb = S.zerlegung_schranke(P, w, C)
                ms = H.wert_der_auswahl(P, w, H.mehrfachstart(P, w, C, SplitMix64(mix_seed(BASIS, tau, idx, 7)), 20))[0]
                ref = max(werte["A"], werte["B"], ms)
                bewiesen = [werte[a] for a in "AB" if status[a] == "optimal"]
                pruefer.pruefe(all(b == ref for b in bewiesen), f"{kl} {tau} {idx}: bewiesener Wert {bewiesen} unter der besten gefundenen Lösung {ref}")
                pruefer.pruefe(len(set(bewiesen)) <= 1, f"{kl} {tau} {idx}: A und B beweisen verschiedene Optima {bewiesen}")
                pruefer.pruefe(ref <= lpb + 1e-6 and lpb <= lpa + 1e-6 and ref <= zb + 1e-9, f"{kl} {tau} {idx}: Schranken unter der gefundenen Lösung")
                cp = -2
                if bewiesen and cp_versuche < 6:
                    cp_versuche += 1
                    wert_cp, st_cp = loese_cpsat(P, w, C, 15.0)
                    pruefer.pruefe(wert_cp is None or wert_cp == ref, f"{kl} {tau} {idx}: CP-SAT {wert_cp} gegen {ref}")
                    cp = -1 if wert_cp is None else wert_cp
                zeilen.append([kl, 30, tau, 100, idx, int(C), status["A"], status["B"], werte["A"], werte["B"], zeit["A"], zeit["B"], lpa, lpb, zb, ms, cp])
                log(f"{kl} tau={tau} idx={idx}: A {status['A']} ({zeit['A']} s, {werte['A']}), B {status['B']} ({zeit['B']} s, {werte['B']}), Referenz {ref}, CP-SAT {cp}")
    return {"basis": BASIS, "limit": LIMIT, "spalten": SPALTEN, "zeilen": zeilen}, pruefer


def main():
    t0 = time.perf_counter()
    text = []

    def log(s=""):
        text.append(s)
        print(s, flush=True)

    daten, pruefer = berechne(log)
    import rqk_befunde as B

    text += B.gross_bericht(daten)
    log(f"Rechenzeit {time.perf_counter() - t0:.0f} s")
    log(pruefer.fertig())
    speichere("rqk_messung_gross", daten, text)


if __name__ == "__main__":
    main()
