"""Jede Zahl der README (Kernbotschaft und Abschnitt „Befunde“) gegen die Rohdaten unter daten/, über dieselben Funktionen wie die App (rqk_befunde).

Die Rohdaten sind eingefroren (Messskripte unter tools/); test_daten.py prüft ihre innere Stimmigkeit und rechnet Stichproben neu.
Zeiten und Gleichstände im Löser stehen bewusst nicht in der README (plattformabhängig)."""

from pathlib import Path

import rqk_befunde as B

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
TEXT = " ".join(README.split())          # Zeilenumbrüche egal
Z = B.kosten_zeilen()
ST = {k: B.klassen_statistik(Z, k) for k in ("Z", "E", "N", "U3", "U6", "K", "G", "KP", "K0", "K15", "K25")}


def komma(x, nd):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def steht(s):
    assert " ".join(s.split()) in TEXT, s


def test_raster_groesse():
    assert len(Z) == 1408 and all(s["m"] == 128 for s in ST.values())
    steht("1408 Instanzen, je Klasse 128")


def test_kernbotschaft():
    ds = sorted(ST[k]["D"] for k in ("E", "N", "K"))
    steht(f"liegt die Lücke von A im Mittel {komma(ds[0], 0)} bis {komma(ds[-1], 0)} Prozentpunkte über der von B")
    steht(f"Bei unabhängig zufälligen Kosten 1 bis 50 sind es nur {komma(ST['Z']['D'], 2)} ± {komma(ST['Z']['se'], 2)}")
    steht(f"mit dem Nutzen fallenden Kosten {komma(ST['G']['D'], 2)} ± {komma(ST['G']['se'], 2)}")
    z10, z20 = B.zerlegung_zaehlung(Z, n=10), B.zerlegung_zaehlung(Z, n=20)
    steht(f"bei 10 Maßnahmen in {z10['besser']} von {z10['m']} Instanzen der Klassen Z, E, K enger als B, bei 20 in {z20['besser']} von {z20['m']}")
    assert (ds[0] > 40 and ds[-1] < 52)
    # „im Mittel stark“: mittlere Lücke von A in E, N, K; B nimmt davon im Mittel etwa 70 bis 73 % weg (Mittel von D ÷ mittlere Lücke von A)
    ga = sorted(ST[k]["gA"] for k in ("E", "N", "K"))
    steht(f"mittlere Lücke von A {komma(ga[0], 1)} bis {komma(ga[-1], 1)} % in den Klassen E, N, K")
    anteile = sorted(ST[k]["D"] / ST[k]["gA"] for k in ("E", "N", "K"))
    assert round(100 * anteile[0]) == 70 and round(100 * anteile[-1]) == 73
    steht("etwa 70 bis 73 % weg")
    # „dort bringt die verstärkte Form im Mittel nur wenig“: D klein, die Lücke von A selbst aber nicht klein
    steht(f"die Lücke von A selbst bleibt dort bei {komma(ST['Z']['gA'], 1)} bzw. {komma(ST['G']['gA'], 1)} %")
    assert ST["Z"]["D"] < 5 and ST["G"]["D"] < 5 and ST["Z"]["gA"] > 9 and ST["G"]["gA"] > 9
    # „vor allem bei dichten Synergien“: in E, N, K wächst D mit der Dichte
    for k in ("E", "N", "K"):
        d = [B.klassen_statistik(Z, k, d=dd)["D"] for dd in (25, 50, 75, 100)]
        assert all(a < b for a, b in zip(d, d[1:])), k
    steht("D wächst bei E, N und K mit der Dichte")


def test_tabelle_je_klasse():
    einord = {"E": "wie E", "N": "wie E", "U3": "wie E", "U6": "dazwischen", "Z": "wie Z", "K": "wie E", "G": "wie Z"}
    namen = {"E": "E: alle 10", "N": "N: 9 bis 11", "U3": "U3: 7 bis 13", "U6": "U6: 4 bis 16", "Z": "Z: 1 bis 50 unabhängig", "K": "K: wachsen mit dem Nutzen", "G": "G: fallen mit dem Nutzen"}
    for k, e in einord.items():
        s = ST[k]
        assert B.einordnung(s["D"]) == e, k
        steht(f"| {namen[k]} | {komma(s['D'], 2)} ± {komma(s['se'], 2)} | {s['gleich']} | {e} |")


def test_besser_gleich_schlechter_und_dichte():
    ok = [r for r in Z if r["opt"] > 0]
    assert len(ok) == 1408
    steht(f"B besser, gleich und schlechter als A in {sum(r['D'] >= 1e-6 for r in ok)}, {sum(abs(r['D']) < 1e-6 for r in ok)} und {sum(r['D'] <= -1e-6 for r in ok)} von {len(ok)} Instanzen")
    assert B.dosis_monoton(ST, ["E", "N", "U3", "U6", "Z"])
    for kl, text in (("E", "(E"), ("Z", "bei Z bleibt es klein:")):
        v = [komma(B.klassen_statistik(Z, kl, d=d)["D"], 1) for d in (25, 50, 75, 100)]
        steht(f"{text} {' / '.join(v)}")
    dz = [B.klassen_statistik(Z, "Z", d=d)["D"] for d in (25, 50, 75, 100)]
    assert dz[3] < dz[2] and max(dz) < 8                                     # bei Z kein weiterer Anstieg von 75 auf 100 %; D bleibt klein
    steht("zwischen 75 und 100 % kein weiterer Anstieg")
    # R2: das Mittel fällt von Schritt zu Schritt, E gegen N ist nicht unterscheidbar (Abstand unter 2 Standardfehlern)
    reihe = ["E", "N", "U3", "U6", "Z"]
    assert all(ST[a]["D"] > ST[b]["D"] for a, b in zip(reihe, reihe[1:]))
    assert ST["E"]["D"] - ST["N"]["D"] < 2 * min(ST["E"]["se"], ST["N"]["se"])
    steht("fällt das Mittel von D von Schritt zu Schritt, ohne dass ein Anstieg über 2 Standardfehler vorkommt")
    steht("E gegen N ist nicht unterscheidbar")
    z25, e25 = B.klassen_statistik(Z, "Z", d=25), B.klassen_statistik(Z, "E", d=25)
    steht(f"bei Z mit Dichte 25 % ist A gleich B in {z25['gleich']} von {z25['m']} Instanzen, bei E mit Dichte 25 % in {e25['gleich']} von {e25['m']}")


def test_ursache_eingriff_und_schichten():
    steht(f"K hat {komma(ST['K']['cvw'], 2)}, zwischen U3 ({komma(ST['U3']['cvw'], 2)}; D {komma(ST['U3']['D'], 2)}) und U6 ({komma(ST['U6']['cvw'], 2)}; D {komma(ST['U6']['D'], 2)}), und doch D = {komma(ST['K']['D'], 2)}")
    e = B.eingriff(Z)
    steht(f"hat D = {komma(e['D_b'], 2)} gegen {komma(e['D_a'], 2)} für K, gepaart je Instanz Differenz {komma(e['diff'], 2)} ± {komma(e['se'], 2)} Prozentpunkte (m = {e['m']})")
    assert B.regel_r4(e["D_b"], e["diff"], e["se"]) == "die Kostenverteilung allein genügt"
    steht(f"K0 {komma(ST['K0']['D'], 2)}, K {komma(ST['K']['D'], 2)}, K15 {komma(ST['K15']['D'], 2)}, K25 {komma(ST['K25']['D'], 2)}")
    assert B.dosis_monoton(ST, ["K0", "K", "K15", "K25"])
    schichten = [B.eingriff(Z, d=d) for d in (25, 50, 75, 100)]
    assert all(s["diff"] > 2 * s["se"] for s in schichten)
    steht("K − KP bei Dichte 25 / 50 / 75 / 100 % gleich " + " / ".join(komma(s["diff"], 2) for s in schichten))
    sp = B.spearman_d(Z, ["E", "N", "U3", "U6", "Z", "K", "G"])
    steht(f"Streuung der Kosten {komma(sp['cvw'], 2)} und mit der Streuung von „Nutzen je Kosten“ {komma(sp['cvr'], 2)} ({sp['m']} Instanzen")


def test_lagrange_und_schnitt():
    d = B.lade("rqk_messung_lagrange")
    s = B.lagrange_statistik(d)
    steht(f"Lagrange-Schranke war gleich dem LP-Wert der Standardform in {s['gleich']} von {s['m']} Instanzen (größte relative Abweichung {s['max_abw']:.2e}".replace(".", ",").replace("e-", "e-"))
    assert s["gleich"] == s["m"] == 108
    zeilen = [dict(zip(d["spalten"], z)) for z in d["zeilen"]]
    assert sum(r["schnitt_gleich"] for r in zeilen) == 324
    steht("traf den aufgezählten Wert in 324 von 324 Preisen")


def test_zerlegung():
    z = {n: B.zerlegung_zaehlung(Z, n=n) for n in (10, 20)}
    steht(f"bei n = 10 in {z[10]['besser']} von {z[10]['m']}, bei n = 20 in {z[20]['besser']} von {z[20]['m']}; weiter als B in {z[10]['schlechter']} bzw. {z[20]['schlechter']}")
    steht(f"klar enger in {z[10]['klar_besser']} bzw. {z[20]['klar_besser']}, klar weiter in {z[10]['klar_schlechter']} bzw. {z[20]['klar_schlechter']}")
    assert not any(B.zerlegung_vorteil(Z, k) for k in ("Z", "E", "K"))
    c = {(k, t): B.zerlegung_zaehlung(Z, (k,), n=10, d=100, tau=t)["besser"] for k in ("E", "K", "Z") for t in (25, 50)}
    steht(f"enger als B in {c['E', 25]} von 8 (E), {c['K', 25]} von 8 (K) und {c['Z', 25]} von 8 (Z) Instanzen, bei Budget 50 % in {c['E', 50]} (E), {c['K', 50]} (K) und {c['Z', 50]} (Z) von 8")
    # „hilft fast nur bei 10 Maßnahmen und Budget 25 %“: je Budget und n gepoolt über Dichten und Klassen Z, E, K
    t = {(n, tau): B.zerlegung_zaehlung(Z, n=n, tau=tau) for n in (10, 20) for tau in (25, 50)}
    steht(f"n = 10 bei Budget 25 % in {t[10, 25]['besser']} von {t[10, 25]['m']} und bei Budget 50 % in {t[10, 50]['besser']} von {t[10, 50]['m']} Instanzen der Klassen Z, E, K")
    assert t[10, 25]["besser"] > 5 * t[10, 50]["besser"] and t[20, 25]["besser"] + t[20, 50]["besser"] == z[20]["besser"] == 1
    steht("hilft die Zerlegung fast nur bei 10 Maßnahmen und Budget 25 %")


def test_gross_n30():
    g = B.gross_zeilen()
    assert len(g) == 18 and B.lade("rqk_messung_gross")["limit"] == 20.0
    steht("**gleichem Limit von 20 s**")
    s = {k: B.gross_statistik(g, k) for k in ("Z", "E", "K")}
    steht(f"Z: A {s['Z']['A']} und B {s['Z']['B']} von 6 bewiesen ({s['Z']['verdikt']}). E: A {s['E']['A']}, B {s['E']['B']} von 6 ({s['E']['verdikt']}). K: A {s['K']['A']}, B {s['K']['B']} von 6 ({s['K']['verdikt']}).")
    assert sum(s[k]["unbewiesen"] for k in s) == 1
    st25 = {k: B.gross_statistik(g, k, 25) for k in ("Z", "E", "K")}
    steht(f"bei Budget 25 %: A {komma(st25['Z']['gA'], 1)} (Z), {komma(st25['E']['gA'], 1)} (E), {komma(st25['K']['gA'], 1)} (K); B {komma(st25['Z']['gB'], 1)} (Z), {komma(st25['E']['gB'], 1)} (E), {komma(st25['K']['gB'], 1)} (K)")
    steht(f"Die Zerlegung war bei n = 30 in {sum(r['gZ'] < r['gB'] - 1e-9 for r in g)} von {len(g)} Instanzen enger als B")
    st50 = {k: B.gross_statistik(g, k, 50) for k in ("E", "K")}
    steht(f"die Neumessung (andere Instanzen) ergibt E: A {st50['E']['A']}, B {st50['E']['B']} von 3 und K: A {st50['K']['A']}, B {st50['K']['B']} von 3")
    cp = [r["cpsat"] for r in g if r["cpsat"] != -2]
    assert len(cp) == 6 and [c for c in cp if c > 0] == [r["ref"] for r in g if r["cpsat"] > 0]
    assert sum(c > 0 for c in cp) == 3 and sum(c == -1 for c in cp) == 3


def test_heuristiken():
    h = B.heuristik_zeilen()
    s = {k: B.heuristik_statistik(h, k) for k in ("Z", "E", "K")}
    assert all(v["m"] == 128 for v in s.values())
    steht("Z " + " / ".join(komma(s["Z"][x], 2) for x in ("greedy", "lokal", "start20")) + "; E " + " / ".join(komma(s["E"][x], 2) for x in ("greedy", "lokal", "start20"))
          + "; K " + " / ".join(komma(s["K"][x], 2) for x in ("greedy", "lokal", "start20")))
    for k, name in (("Z", "in Z"), ("E", "in E"), ("K", "in K")):
        steht(f"{name} " + " / ".join(str(s[k][x]) for x in ("trifft_greedy", "trifft_lokal", "trifft_start20")))
    steht(f"in Z sind es {s['Z']['trifft_start20']} von 128")


def test_handbeispiel_zahlen_der_readme():
    steht("das Optimum 3, das Schnittmodell meldet 6")
