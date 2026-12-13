"""Schranken für den quadratischen Rucksack: Zerlegung je Maßnahme, Lagrange-Schranke und der Schnitt (Min-Cut) ohne Rucksackzeile.

Alle Funktionen gelten für Synergien >= 0. Die Zerlegungsschranke ist eine eigene Vereinfachung (kein Verfahren aus der Literatur).
"""

from fractions import Fraction

import numpy as np

from rqk_exakt import alle_werte, knap01


def symmetrisch(P: np.ndarray) -> np.ndarray:
    """Synergien symmetrisch mit Nulldiagonale (die Eigenwerte stehen in P[i, i])."""
    return np.triu(P, 1) + np.triu(P, 1).T


# ------------------------------------------------------------------------------------------------ Zerlegung je Maßnahme
def zerlegungswerte(P: np.ndarray, w: np.ndarray, C: int) -> list[int]:
    """2·q_i = 2·p_ii + u_i, u_i = bester Wert des Teilrucksacks über die Synergien der Maßnahme i bei dem Budget C − w_i (ganze Zahlen)."""
    n = len(w)
    S = symmetrisch(P)
    q2 = []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        u = knap01([int(S[i, j]) for j in idx], [int(w[j]) for j in idx], C - int(w[i]))
        q2.append(2 * int(P[i, i]) + u)
    return q2


def zerlegung_schranke(P: np.ndarray, w: np.ndarray, C: int) -> float:
    """Obere Schranke 'Zerlegung je Maßnahme' (ZB01). Für jede zulässige Auswahl x gilt f(x) = Σ x_i [p_ii + ½ Σ_{j != i} p_ij x_j];
    ist x_i = 1, so ist x ohne i zulässig für das Budget C − w_i, also Σ_{j != i} p_ij x_j <= u_i. Damit f(x) <= Σ x_i q_i mit q_i = p_ii + u_i / 2,
    und die Schranke ist der beste 0/1-Rucksack mit den Werten q_i (Kosten w_i, Budget C)."""
    return knap01(zerlegungswerte(P, w, C), [int(x) for x in w], C) / 2.0


# ------------------------------------------------------------------------------------------------ Lagrange: Rucksackzeile in die Zielfunktion
def _obere_huelle(punkte: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Obere konvexe Hülle (Gewicht, Wert) einer nach Gewicht sortierten Punktliste mit verschiedenen Gewichten (ganze Zahlen, exakt)."""
    h: list[tuple[int, int]] = []
    for p in punkte:
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:  # h[-1] liegt nicht oberhalb der Strecke h[-2] -> p
                h.pop()
            else:
                break
        h.append(p)
    return h


def beste_je_gewicht(P: np.ndarray, w: np.ndarray) -> list[tuple[int, int]]:
    """Je vorkommendem Gesamtgewicht der bestmögliche Zielwert (über alle Teilmengen), nach Gewicht sortiert."""
    V, W = alle_werte(P, w)
    order = np.argsort(W, kind="stable")
    Ws, Vs = W[order], V[order]
    start = np.flatnonzero(np.concatenate([[True], Ws[1:] != Ws[:-1]]))
    best = np.maximum.reduceat(Vs, start)
    return [(int(a), int(b)) for a, b in zip(Ws[start], best)]


def lagrange_schranke(P: np.ndarray, w: np.ndarray, C: int) -> dict:
    """min über λ >= 0 von φ(λ) = λ·C + max_S [f(S) − λ·w(S)] (max über ALLE Teilmengen, exakt in Brüchen).
    φ ist konvex und stückweise linear; das Minimum liegt bei λ = 0 oder an einem Knick, also an einer Steigung der oberen Hülle der Punkte (Gewicht, bester Wert).
    Rückgabe: L (Fraction), lam (Fraction, kleinstes Minimum), huelle, gewichte_beste (Kosten der gleich guten Teilmengen bei lam: kleinste und größte)."""
    huelle = _obere_huelle(beste_je_gewicht(P, w))
    kandidaten = {Fraction(0)}
    for (x1, y1), (x2, y2) in zip(huelle, huelle[1:]):
        if y2 > y1:
            kandidaten.add(Fraction(y2 - y1, x2 - x1))

    def phi(lam: Fraction) -> Fraction:
        return lam * C + max(y - lam * x for x, y in huelle)

    lam = min(sorted(kandidaten), key=lambda t: (phi(t), t))
    top = max(y - lam * x for x, y in huelle)
    gleich = [x for x, y in huelle if y - lam * x == top]
    return {"L": phi(lam), "lam": lam, "huelle": huelle, "gewichte_beste": (min(gleich), max(gleich))}


def lagrange_kurve(huelle: list[tuple[int, int]], C: int, lams) -> np.ndarray:
    """φ(λ) = λ·C + max_S [f(S) − λ·w(S)] an den Stellen `lams` (Gleitkomma, aus den Hüllenpunkten)."""
    lams = np.asarray(lams, dtype=float)
    x = np.array([p[0] for p in huelle], dtype=float)
    y = np.array([p[1] for p in huelle], dtype=float)
    return lams * C + (y[None, :] - lams[:, None] * x[None, :]).max(axis=1)


# ------------------------------------------------------------------------------------------------ Schnitt (Picard) ohne Rucksackzeile
def _maxfluss(nn: int, kanten, s: int, t: int):
    """Edmonds-Karp (exakte Zahlen: ganze Zahlen oder Brüche). Rückgabe (Fluss, im Restnetz von s erreichbare Knoten)."""
    cap = [dict() for _ in range(nn)]
    for u, v, c in kanten:
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v].setdefault(u, 0)
    fluss = 0
    while True:
        vor = {s: None}
        schlange = [s]
        k = 0
        while k < len(schlange) and t not in vor:
            u = schlange[k]
            k += 1
            for v, c in cap[u].items():
                if c > 0 and v not in vor:
                    vor[v] = u
                    schlange.append(v)
        if t not in vor:
            return fluss, set(vor)
        engpass = None
        v = t
        while vor[v] is not None:
            c = cap[vor[v]][v]
            engpass = c if engpass is None or c < engpass else engpass
            v = vor[v]
        v = t
        while vor[v] is not None:
            cap[vor[v]][v] -= engpass
            cap[v][vor[v]] += engpass
            v = vor[v]
        fluss += engpass


def schnitt_auswahl(P: np.ndarray, a) -> tuple:
    """Beste Auswahl OHNE Rucksackzeile: max Σ a_i x_i + Σ_{i<j} p_ij x_i x_j mit p_ij >= 0 und a_i beliebigen Vorzeichens (ganze Zahlen oder Brüche).
    Gewichtsmaximale abgeschlossene Menge (Picard 1976): ein Knoten je Paar mit dem Gewinn p_ij verlangt beide Maßnahmen; Wert = Summe der positiven
    Gewinne minus Wert des kleinsten Schnitts. Rückgabe (Wert, Auswahl als Tupel, kleinste beste Menge)."""
    n = len(a)
    if (np.triu(P, 1) < 0).any():
        raise ValueError("der Schnitt gilt nur für Synergien >= 0")
    pr = [(i, j) for i in range(n) for j in range(i + 1, n) if P[i, j] > 0]
    nn = n + len(pr) + 2
    s, t = nn - 2, nn - 1
    unendlich = 10 ** 12
    kanten, pos = [], 0
    for i in range(n):
        if a[i] > 0:
            kanten.append((s, i, a[i]))
            pos += a[i]
        elif a[i] < 0:
            kanten.append((i, t, -a[i]))
    for k, (i, j) in enumerate(pr):
        kanten.append((s, n + k, int(P[i, j])))
        pos += int(P[i, j])
        kanten += [(n + k, i, unendlich), (n + k, j, unendlich)]
    fluss, quelle = _maxfluss(nn, kanten, s, t)
    return pos - fluss, tuple(i for i in range(n) if i in quelle)


def schnitt_bei_preis(P: np.ndarray, w: np.ndarray, lam: Fraction) -> tuple:
    """Schnitt bei dem Preis λ je Kosteneinheit: max f(S) − λ·w(S) über alle Mengen S (ohne Budget). Rückgabe (Wert, Auswahl)."""
    lam = Fraction(lam)
    return schnitt_auswahl(P, [Fraction(int(P[i, i])) - lam * int(w[i]) for i in range(len(w))])
