"""Orakel-Tests gegen die Definition (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK 2): unabhängige Referenzen für das Optimum und jede Schranke.

1. Aufzählung aller 2^n Auswahlen gegen eine reine Python-Schleife, die den Zielwert aus der Definition rechnet (n <= 12, 30 Instanzen).
2. Optimum gegen das ganzzahlige Modell (scipy.milp, mip_rel_gap = 0, Status 0 verlangt) bei n bis 18.
3. Optimum gegen ein zweites Verfahren: CP-SAT mit einem Arbeiter (nur wenn ortools installiert ist).
4. Min-Cut gegen Aufzählung; Lagrange-Schranke gleich LP A; LP B <= LP A; Optimum <= LP B; Optimum <= Zerlegungsschranke."""

import itertools

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

import rqk_exakt as X
import rqk_instanzen as I
import rqk_modell as M
import rqk_schranken as S


def reine_aufzaehlung(P, w, C):
    n = len(w)
    best = 0
    for bits in itertools.product((0, 1), repeat=n):
        if sum(w[i] * bits[i] for i in range(n)) > C:
            continue
        wert = sum(P[i][i] * bits[i] for i in range(n)) + sum(P[i][j] * bits[i] * bits[j] for i in range(n) for j in range(i + 1, n))
        best = max(best, int(wert))
    return best


def milp_optimum(P, w, C):
    """Ganzzahliges Modell mit y_ij <= x_i, y_ij <= x_j (Form A mit Ganzzahligkeit) und mip_rel_gap = 0."""
    n = len(w)
    pr = M.paare(P)
    nv = n + len(pr)
    c = np.zeros(nv)
    for i in range(n):
        c[i] = -float(P[i, i])
    rows, ub = [], []
    row = np.zeros(nv)
    row[:n] = w
    rows.append(row)
    ub.append(C)
    for k, (i, j) in enumerate(pr):
        c[n + k] = -float(P[i, j])
        for t in (i, j):
            r = np.zeros(nv)
            r[n + k], r[t] = 1.0, -1.0
            rows.append(r)
            ub.append(0.0)
    res = milp(c, constraints=LinearConstraint(np.array(rows), -np.inf, np.array(ub)), integrality=np.ones(nv), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    assert res.status == 0, res.message
    return int(round(-res.fun))


@pytest.mark.parametrize("idx", range(30))
def test_aufzaehlung_gegen_reine_schleife(idx):
    klasse = ("Z", "E", "K")[idx % 3]
    P, w, c = I.erzeuge(8 + idx % 5, (25, 50, 75, 100)[idx % 4], klasse, (25, 50)[idx % 2], 9100 + idx, 0)
    assert X.aufzaehlung(P, w, c)["opt"] == reine_aufzaehlung(P.tolist(), w.tolist(), c)


@pytest.mark.parametrize("klasse", ["Z", "E", "K", "G"])
def test_aufzaehlung_gegen_milp_bei_n_18(klasse):
    P, w, c = I.erzeuge(18, 50, klasse, 25, 9200, 0)
    assert X.aufzaehlung(P, w, c)["opt"] == milp_optimum(P, w, c)


def test_milp_gegen_cpsat_mit_einem_arbeiter():
    cp_model = pytest.importorskip("ortools.sat.python.cp_model")
    P, w, c = I.erzeuge(18, 50, "E", 25, 9201, 0)
    n = len(w)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    terme = [int(P[i, i]) * x[i] for i in range(n)]
    for i, j in M.paare(P):
        y = m.NewBoolVar(f"y{i}_{j}")
        m.AddMultiplicationEquality(y, [x[i], x[j]])
        terme.append(int(P[i, j]) * y)
    m.Add(sum(int(w[i]) * x[i] for i in range(n)) <= int(c))
    m.Maximize(sum(terme))
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.max_time_in_seconds = 60
    assert s.Solve(m) == cp_model.OPTIMAL
    assert int(round(s.ObjectiveValue())) == X.aufzaehlung(P, w, c)["opt"] == milp_optimum(P, w, c)


@pytest.mark.parametrize("idx", range(20))
def test_schranken_ordnung_und_lagrange_gleich_lp_a(idx):
    klasse = ("Z", "E", "K", "N")[idx % 4]
    P, w, c = I.erzeuge(10 + idx % 5, (25, 50, 75, 100)[idx % 4], klasse, (25, 50)[idx % 2], 9300 + idx, 0)
    opt = X.aufzaehlung(P, w, c)["opt"]
    a, b = M.lp_wert(P, w, c, "A"), M.lp_wert(P, w, c, "B")
    assert opt <= b + 1e-6 <= a + 2e-6
    assert opt <= S.zerlegung_schranke(P, w, c) + 1e-9
    assert float(S.lagrange_schranke(P, w, c)["L"]) == pytest.approx(a, rel=1e-9)


@pytest.mark.parametrize("idx", range(10))
def test_min_cut_gleich_aufzaehlung_ohne_budget(idx):
    P, w, _ = I.erzeuge(10, (25, 50, 100)[idx % 3], "Z", 25, 9400 + idx, 0)
    lam = 2
    wert, sel = S.schnitt_bei_preis(P, w, lam)
    V, W = X.alle_werte(P, w)
    assert wert == (V - lam * W).max()
    f, k = X.wert_gewicht(P, w, sel)
    assert f - lam * k == wert


@pytest.mark.parametrize("idx", range(10))
def test_pruefer_rechnet_die_auswahl_aus_der_definition_neu(idx):
    P, w, c = I.erzeuge(12, 75, "K", 50, 9500 + idx, 0)
    a = X.aufzaehlung(P, w, c)
    wert, kosten = X.wert_gewicht(P, w, a["auswahl"])
    assert wert == a["opt"] == reine_aufzaehlung(P.tolist(), w.tolist(), c) and kosten <= c
