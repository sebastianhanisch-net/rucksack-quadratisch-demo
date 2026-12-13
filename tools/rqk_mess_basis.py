"""Gemeinsame Bausteine der Messskripte (tools/rqk_mess_*.py): Pfade, Ein- und Ausgabe der Rohdaten, MILP über HiGHS (scipy), Prüfzähler.

Alle Skripte schreiben nach daten/ und geben am Ende `GESAMT: <n> Prüfungen, <m> Fehler` aus. Aufruf immer mit dem Python des Test-venv und `< /dev/null`.
"""

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

WURZEL = Path(__file__).resolve().parent.parent
DATEN = WURZEL / "daten"
sys.path.insert(0, str(WURZEL))

import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402

import rqk_modell as M  # noqa: E402

MESS_BASIS = 100400  # Mess-Seeds ab 100000; Abstimm-Seeds (Voreinstellungen) 9000 bis 9019, getrennt davon


class Pruefer:
    """Zählt Prüfungen und Fehler; `fertig()` gibt die Schlusszeile aus."""

    def __init__(self, log=print):
        self.n = 0
        self.fehler = 0
        self.log = log

    def pruefe(self, bedingung: bool, text: str) -> None:
        self.n += 1
        if not bedingung:
            self.fehler += 1
            self.log(f"FEHLER: {text}")

    def fertig(self) -> str:
        return f"GESAMT: {self.n} Prüfungen, {self.fehler} Fehler"


def speichere(name: str, daten: dict, zeilen_text: list[str]) -> None:
    DATEN.mkdir(exist_ok=True)
    (DATEN / f"{name}.json").write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    (DATEN / f"{name}.txt").write_text("\n".join(zeilen_text) + "\n", encoding="utf-8")


def lade(name: str) -> dict:
    return json.loads((DATEN / f"{name}.json").read_text(encoding="utf-8"))


def gleich_gerundet(a, b, rel=1e-7) -> bool:
    """Gleitkommawerte aus zwei Läufen: gleich bis auf die Rundung (Windows gegen Linux); ganze Zahlen exakt."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or isinstance(a, bool) or isinstance(a, int) and isinstance(b, int):
        return a == b
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-9)


def zeilen_gleich(alt: list, neu: list) -> bool:
    return len(alt) == len(neu) and all(len(x) == len(y) and all(gleich_gerundet(p, q) for p, q in zip(x, y)) for x, y in zip(alt, neu))


def loese_milp(P, w, C, art: str, limit: float):
    """Ganzzahlige Lösung der Linearisierung `art` mit HiGHS (scipy.optimize.milp, relative Lücke 0) unter dem Zeitlimit `limit` Sekunden.
    Rückgabe (status, x_auswahl oder None, Zielwert aus dem Löser oder None, Sekunden). status: 'optimal' nur bei scipy-Status 0 (bewiesen),
    'limit' bei Status 1 (mit oder ohne Lösung), sonst 'fehler'. Die App und alle Zahlen rechnen den Zielwert aus der Auswahl NEU (rqk_exakt.wert_gewicht)."""
    import time

    c, A, b = M.baue_lp(P, w, C, art)
    n = len(w)
    t0 = time.perf_counter()
    res = milp(-c, constraints=LinearConstraint(A, -np.inf, b), integrality=np.array([1] * n + [0] * (len(c) - n)), bounds=Bounds(0, 1),
               options={"time_limit": float(limit), "mip_rel_gap": 0.0, "disp": False})
    dt = time.perf_counter() - t0
    status = "optimal" if res.status == 0 else ("limit" if res.status == 1 else "fehler")
    x = None if res.x is None else [i for i in range(n) if res.x[i] > 0.5]
    return status, x, (None if res.x is None else float(-res.fun)), dt


def mittel_se(xs) -> tuple[float, float]:
    xs = np.asarray(list(xs), dtype=float)
    k = len(xs)
    return float(xs.mean()), (float(xs.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan"))


def loese_cpsat(P, w, C, limit: float):
    """Zweiter Löser (CP-SAT, ein Worker, Wanduhr-Limit): Rückgabe (Zielwert aus der Auswahl neu gerechnet, 'optimal' bei bewiesen), sonst (None, 'offen')."""
    from ortools.sat.python import cp_model

    import rqk_exakt as X

    n = len(w)
    mdl = cp_model.CpModel()
    x = [mdl.NewBoolVar(f"x{i}") for i in range(n)]
    mdl.Add(sum(int(w[i]) * x[i] for i in range(n)) <= int(C))
    ziel = []
    for i in range(n):
        ziel.append(int(P[i, i]) * x[i])
        for j in range(i + 1, n):
            if P[i, j] > 0:
                y = mdl.NewBoolVar(f"y{i}_{j}")
                mdl.AddImplication(y, x[i])
                mdl.AddImplication(y, x[j])
                ziel.append(int(P[i, j]) * y)
    mdl.Maximize(sum(ziel))
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.max_time_in_seconds = float(limit)
    st = s.Solve(mdl)
    if st != cp_model.OPTIMAL:
        return None, "offen"
    return X.wert_gewicht(P, w, [i for i in range(n) if s.Value(x[i])])[0], "optimal"
