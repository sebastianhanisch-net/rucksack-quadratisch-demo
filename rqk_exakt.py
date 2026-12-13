"""Exakte Bausteine: Wert einer Auswahl, Aufzählung aller Teilmengen (n <= 22) und der 0/1-Rucksack (DP) als Hilfe der Schranken.

Der Prüfer `wert_gewicht` rechnet aus der Auswahlliste neu und benutzt kein Modell; die Aufzählung ist das Orakel aller Lücken der App."""

import numpy as np

from rqk_dp import knap01 as _dp_knap01

AUFZAEHLUNG_N_MAX = 22


def wert_gewicht(P: np.ndarray, w: np.ndarray, auswahl) -> tuple[int, int]:
    """(Zielwert, Kosten) der Auswahl (Liste von Indizes), direkt aus der Definition: Eigenwerte plus Synergien der gewählten Paare."""
    s = sorted(set(int(i) for i in auswahl))
    wert = sum(int(P[i, i]) for i in s) + sum(int(P[i, j]) for a, i in enumerate(s) for j in s[a + 1:])
    return wert, sum(int(w[i]) for i in s)


def alle_werte(P: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zielwert und Kosten ALLER 2^n Teilmengen; Bit k des Index gehört zur Maßnahme k (Index 0 = leere Menge)."""
    n = len(w)
    if n > AUFZAEHLUNG_N_MAX:
        raise ValueError(f"Aufzählung nur bis n = {AUFZAEHLUNG_N_MAX}")
    V = np.zeros(1, dtype=np.int64)
    W = np.zeros(1, dtype=np.int64)
    for k in range(n):
        L = np.zeros(1, dtype=np.int64)
        for j in range(k):
            L = np.concatenate([L, L + P[j, k]])
        V = np.concatenate([V, V + P[k, k] + L])
        W = np.concatenate([W, W + w[k]])
    return V, W


def aufzaehlung(P: np.ndarray, w: np.ndarray, C: int) -> dict:
    """Bester Zielwert unter dem Budget: {'opt', 'auswahl' (eine beste, kleinster Index), 'anzahl' (Zahl der besten Auswahlen)}."""
    V, W = alle_werte(P, w)
    zul = np.where(W <= C, V, -1)
    opt = int(zul.max())
    idx = int(np.argmax(zul))
    return {"opt": opt, "auswahl": [k for k in range(len(w)) if (idx >> k) & 1], "anzahl": int((zul == opt).sum())}


def knap01(werte, gewichte, kap: int) -> int:
    """Bester Wert eines 0/1-Rucksacks (DP über die Kapazität): die gemeinsame Kopie `rqk_dp.knap01` (Stück 1 ist der Besitzer); negative Kapazität gibt 0."""
    if int(kap) < 0:
        return 0
    return _dp_knap01(werte, gewichte, int(kap))
