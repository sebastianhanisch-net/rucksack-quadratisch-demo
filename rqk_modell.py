"""Die beiden Linearisierungen des quadratischen Rucksacks und ihre LP-Relaxation.

Aufgabe: maximiere f(x) = Σ p_ii x_i + Σ_{i<j} p_ij x_i x_j über x in {0,1}^n mit Σ w_i x_i <= C, alle p_ij >= 0 (Synergien).
Linearisierung: für jedes Paar mit p_ij > 0 eine Variable y_ij, die x_i · x_j ersetzt.
  A (Standardform): y_ij <= x_i, y_ij <= x_j und die Rucksackzeile.
  B (verstärkt, üblich nach Billionnet und Calmels): A plus je Maßnahme i die Zeile Σ_{j != i} w_j y_ij <= (C - w_i) x_i.
Alle Zeilen von A stehen auch in B, deshalb gilt LP-Wert B <= LP-Wert A (ein Satz, keine Messung).
Mit negativen Synergien ist die Linearisierung ungültig (y würde auf 0 fallen, um die Strafe zu sparen): `paare` weist sie ab.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def paare(P: np.ndarray) -> list[tuple[int, int]]:
    """Paare (i, j), i < j, mit Synergie > 0. Negative Synergien gehören nicht in dieses Modell."""
    if (np.triu(P, 1) < 0).any():
        raise ValueError("die Linearisierung gilt nur für Synergien >= 0")
    n = P.shape[0]
    return [(i, j) for i in range(n) for j in range(i + 1, n) if P[i, j] > 0]


def baue_lp(P: np.ndarray, w: np.ndarray, C: int, art: str):
    """Zielvektor c (zu maximieren), Zeilen A_ub x <= b_ub über (x_1..x_n, y_1..y_m). art 'A' oder 'B'."""
    if art not in ("A", "B"):
        raise ValueError("art muss 'A' oder 'B' sein")
    n = len(w)
    pr = paare(P)
    m = len(pr)
    c = np.concatenate([np.diag(P).astype(float), np.array([P[i, j] for i, j in pr], dtype=float)])
    rows, cols, vals, b = [], [], [], []
    r = 0
    for i in range(n):  # Rucksackzeile
        rows.append(r)
        cols.append(i)
        vals.append(float(w[i]))
    b.append(float(C))
    r += 1
    for k, (i, j) in enumerate(pr):  # y_ij <= x_i, y_ij <= x_j
        for t in (i, j):
            rows += [r, r]
            cols += [n + k, t]
            vals += [1.0, -1.0]
            b.append(0.0)
            r += 1
    if art == "B":
        for i in range(n):
            terme = [(n + k, float(w[j] if a == i else w[a])) for k, (a, j) in enumerate(pr) if i in (a, j)]
            if terme:
                for col, val in terme:
                    rows.append(r)
                    cols.append(col)
                    vals.append(val)
                rows.append(r)
                cols.append(i)
                vals.append(-float(C - w[i]))
                b.append(0.0)
                r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, n + m)).tocsr()
    return c, A, np.array(b)


def lp_wert(P: np.ndarray, w: np.ndarray, C: int, art: str) -> float:
    """Optimalwert der LP-Relaxation (0 <= x, y <= 1) der Linearisierung `art`."""
    return lp_loesung(P, w, C, art)[0]


def lp_loesung(P: np.ndarray, w: np.ndarray, C: int, art: str):
    """(Wert, x) der LP-Relaxation; x sind die n Auswahlvariablen (Bruchzahlen erlaubt)."""
    c, A, b = baue_lp(P, w, C, art)
    res = linprog(-c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP nicht gelöst: {res.message}")
    return float(-res.fun), np.array(res.x[: len(w)])
