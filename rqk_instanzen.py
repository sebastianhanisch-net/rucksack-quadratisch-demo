"""Erzeuger der erfundenen Instanzen: n Maßnahmen mit Eigenwerten, Synergien und Kosten (Paarwert-Instanzen, kein Pisinger-Erzeuger).

P ist eine obere Dreiecksmatrix: P[i, i] = Eigenwert der Maßnahme i, P[i, j] (i < j) = Synergie, die nur zählt, wenn beide gewählt sind.
Jeder Eintrag ist mit der Wahrscheinlichkeit `dichte` Prozent ungleich 0, dann gleichverteilt 1 bis 100. Die Kosten w_i hängen von der Kostenklasse ab,
das Budget ist C = tau Prozent der Kostensumme (mindestens die größten Kosten). Jede Zelle bekommt einen eigenen Zufallsstrom aus
`mix_seed(basis, n, dichte, Kennung der Klasse, tau, idx)`; die Oberfläche benutzt idx = 0 und ihren Zufalls-Seed als Basis.
"""

import numpy as np

from rqk_rng import SplitMix64, mix_seed

KLASSEN_APP = ("Z", "E", "N", "K", "G", "KP")  # Auswahl der Oberfläche
KLASSEN_MESSUNG = ("Z", "E", "N", "U3", "U6", "K", "G", "KP", "K0", "K15", "K25")

# Kennung im Zufallsstrom (die Zahlen sind Teil der Definition: sie legen fest, welche Instanz ein Zufalls-Seed ergibt)
KENNUNG = {"Z": 1, "E": 2, "K": 3, "N": 4, "G": 5, "U3": 6, "U6": 7, "K0": 3, "K15": 3, "K25": 3, "KP": 3}
KENNUNG_UMVERTEILEN = 9
KOPPLUNG_RAUSCHEN = {"K": 5, "K0": 0, "K15": 15, "K25": 25, "KP": 5}

KLASSEN_TEXT = {
    "Z": "Z: Kosten 1 bis 50, unabhängig vom Nutzen",
    "E": "E: alle Kosten gleich (10)",
    "N": "N: Kosten fast gleich (9 bis 11)",
    "K": "K: Kosten wachsen mit dem Nutzen der Maßnahme",
    "G": "G: Kosten fallen mit dem Nutzen der Maßnahme",
    "KP": "KP: Kosten von K, zufällig neu verteilt",
}


def nutzen_je_massnahme(P: np.ndarray) -> np.ndarray:
    """Wert einer Maßnahme = Eigenwert plus Summe ihrer Synergien (symmetrisch gelesen)."""
    return (P + np.triu(P, 1).T).sum(axis=1)


def kosten(klasse: str, P: np.ndarray, r: SplitMix64, basis: int, n: int, dichte: int, tau: int, idx: int) -> np.ndarray:
    """Kosten w_i der Kostenklasse. Z: 1 bis 50 zufällig; E: alle 10; N, U3, U6: gleichverteilt 9 bis 11, 7 bis 13, 4 bis 16;
    K: 50 · Wert ÷ größter Wert ± Rauschen (K0, K15, K25: Rauschen 0, 15, 25), auf 1 bis 50 begrenzt; G: wie K, aber 50 · (1 − Wert ÷ größter Wert);
    KP: die Kosten von K, nach einem eigenen Zufallsstrom zufällig auf die Maßnahmen umverteilt (gleiche Verteilung, Kopplung zerstört)."""
    v = nutzen_je_massnahme(P)
    vmax = int(v.max())
    if klasse == "Z":
        w = [r.randint(1, 50) for _ in range(n)]
    elif klasse == "E":
        w = [10] * n
    elif klasse == "N":
        w = [r.randint(9, 11) for _ in range(n)]
    elif klasse == "U3":
        w = [r.randint(7, 13) for _ in range(n)]
    elif klasse == "U6":
        w = [r.randint(4, 16) for _ in range(n)]
    elif klasse in KOPPLUNG_RAUSCHEN:
        rau = KOPPLUNG_RAUSCHEN[klasse]
        w = []
        for i in range(n):
            if vmax <= 0:
                w.append(r.randint(1, 50))
                continue
            basiswert = int(round(50.0 * int(v[i]) / vmax))
            w.append(min(50, max(1, basiswert + (r.randint(-rau, rau) if rau > 0 else 0))))
        if klasse == "KP":
            r2 = SplitMix64(mix_seed(basis, n, dichte, KENNUNG_UMVERTEILEN, tau, idx))
            r2.shuffle(w)
    elif klasse == "G":
        w = [min(50, max(1, int(round(50.0 * (1.0 - int(v[i]) / vmax))) + r.randint(-5, 5))) if vmax > 0 else r.randint(1, 50) for i in range(n)]
    else:
        raise ValueError(f"unbekannte Kostenklasse {klasse!r}")
    return np.array(w, dtype=np.int64)


def erzeuge(n: int, dichte: int, klasse: str, tau: int, basis: int, idx: int = 0, eigen0: bool = False):
    """(P, w, C) einer Instanz. `eigen0`: alle Eigenwerte auf 0 gesetzt (nach dem Ziehen, die Synergien und Kosten bleiben die der Klasse)."""
    r = SplitMix64(mix_seed(basis, n, dichte, KENNUNG[klasse], tau, idx))
    P = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i, n):
            if r.random() < dichte / 100.0:
                P[i, j] = r.randint(1, 100)
    w = kosten(klasse, P, r, basis, n, dichte, tau, idx)
    if eigen0:
        P = P.copy()
        np.fill_diagonal(P, 0)
    C = max(int(w.max()), int(round(tau / 100.0 * int(w.sum()))))
    return P, w, C
