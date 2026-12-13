"""Heuristiken für den quadratischen Rucksack: Greedy, lokale Suche und Mehrfachstart (n <= 20 live)."""

import numpy as np

from rqk_exakt import wert_gewicht
from rqk_rng import SplitMix64


def _wert(P: np.ndarray, S: np.ndarray) -> int:
    idx = np.flatnonzero(S)
    return int(P[np.ix_(idx, idx)].sum())  # nur die obere Dreiecksmatrix ist belegt


def greedy(P: np.ndarray, w: np.ndarray, C: int) -> np.ndarray:
    """Wiederholt die Maßnahme mit dem größten Zuwachs (Eigenwert plus Synergien zur bisherigen Auswahl) je Kosteneinheit, solange der Zuwachs > 0 ist."""
    n = len(w)
    Ps = P + np.triu(P, 1).T
    S = np.zeros(n, dtype=bool)
    last = 0
    while True:
        best, bi = 0.0, -1
        for i in range(n):
            if S[i] or last + w[i] > C:
                continue
            zuwachs = P[i, i] + (Ps[i, S].sum() if S.any() else 0)
            if zuwachs > 0 and zuwachs / w[i] > best:
                best, bi = zuwachs / w[i], i
        if bi < 0:
            return S
        S[bi] = True
        last += int(w[bi])


def lokale_suche(P: np.ndarray, w: np.ndarray, C: int, S: np.ndarray) -> np.ndarray:
    """Ab S: wiederholt der beste Zug aus Hinzufügen, Entfernen oder Tauschen (eine Maßnahme raus, eine rein), solange er den Wert erhöht."""
    n = len(w)
    Ps = P + np.triu(P, 1).T
    S = S.copy()
    cur = _wert(P, S)
    while True:
        last = int(w[S].sum())
        best, zug = cur, None
        beitrag = np.diag(P) + (Ps - np.diag(np.diag(Ps))) @ S.astype(np.int64)
        for i in range(n):
            if not S[i] and last + w[i] <= C and cur + beitrag[i] > best:
                best, zug = cur + beitrag[i], ("a", i)
            if S[i] and cur - beitrag[i] > best:
                best, zug = cur - beitrag[i], ("d", i)
        for i in range(n):
            if not S[i]:
                continue
            for j in range(n):
                if S[j] or last - w[i] + w[j] > C:
                    continue
                v = cur - beitrag[i] + beitrag[j] - Ps[j, i]
                if v > best:
                    best, zug = v, ("s", i, j)
        if zug is None:
            return S
        if zug[0] == "a":
            S[zug[1]] = True
        elif zug[0] == "d":
            S[zug[1]] = False
        else:
            S[zug[1]], S[zug[2]] = False, True
        cur = int(best)


def mehrfachstart(P: np.ndarray, w: np.ndarray, C: int, r: SplitMix64, starts: int = 20) -> np.ndarray:
    """Beste lokale Suche aus `starts` zufälligen zulässigen Anfangsauswahlen (Reihenfolge gemischt, jede Maßnahme mit Wahrscheinlichkeit ½, wenn sie passt)."""
    n = len(w)
    bestes, bw = np.zeros(n, dtype=bool), -1
    for _ in range(starts):
        order = list(range(n))
        r.shuffle(order)
        S = np.zeros(n, dtype=bool)
        last = 0
        for i in order:
            if last + w[i] <= C and r.random() < 0.5:
                S[i] = True
                last += int(w[i])
        S = lokale_suche(P, w, C, S)
        v = _wert(P, S)
        if v > bw:
            bestes, bw = S, v
    return bestes


def wert_der_auswahl(P: np.ndarray, w: np.ndarray, S: np.ndarray) -> tuple[int, int]:
    """(Zielwert, Kosten) einer Auswahl als Bool-Vektor, über den unabhängigen Prüfer."""
    return wert_gewicht(P, w, np.flatnonzero(S))
