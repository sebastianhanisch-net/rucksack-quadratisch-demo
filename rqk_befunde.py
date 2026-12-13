"""Gemessene Befunde aus den Rohdaten unter daten/ (erzeugt von tools/rqk_mess_*.py).

App und README zeigen nur Zahlen, die hier aus den Rohdaten gerechnet werden; tests/test_claims.py vergleicht README-Sätze damit.
Alle Instanzen sind erfunden. Lücke = (Schranke − Optimum) ÷ Optimum in Prozent; D = Lücke A − Lücke B in Prozentpunkten (gepaart je Instanz).
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DATEN = Path(__file__).resolve().parent / "daten"
RAUSCHEN_PP = 2.0  # Rauschregel: Unterschiede unter 2 Prozentpunkten gelten als „kein klarer Unterschied“


@lru_cache(maxsize=None)
def lade(name: str) -> dict:
    return json.loads((DATEN / f"{name}.json").read_text(encoding="utf-8"))


def mittel_se(xs) -> tuple[float, float]:
    xs = np.asarray(list(xs), dtype=float)
    k = len(xs)
    return float(xs.mean()), (float(xs.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan"))


def rang_korrelation(x, y) -> float:
    """Spearman: Pearson-Korrelation der Ränge (Mittelränge bei Gleichstand)."""
    from scipy.stats import rankdata

    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def luecke(schranke: float, opt: float) -> float:
    """(Schranke − Optimum) ÷ Optimum in Prozent; Optimum 0: nicht definiert (nan)."""
    return 100.0 * (schranke - opt) / opt if opt > 0 else float("nan")


# ------------------------------------------------------------------------------------------------ B1: Kostenstruktur


def kosten_zeilen(daten: dict | None = None) -> list[dict]:
    """Die Rohzeilen als Wörterbücher mit den abgeleiteten Größen gA, gB, D, gZ (Lücke der Zerlegung); Optimum 0 ergibt nan."""
    daten = daten or lade("rqk_messung_kosten")
    out = []
    for z in daten["zeilen"]:
        r = dict(zip(daten["spalten"], z))
        r["gA"], r["gB"], r["gZ"] = luecke(r["lpA"], r["opt"]), luecke(r["lpB"], r["opt"]), luecke(r["zb"], r["opt"])
        r["D"] = r["gA"] - r["gB"]
        out.append(r)
    return out


def _gueltig(zz):
    return [r for r in zz if r["opt"] > 0]


def klassen_statistik(zeilen: list[dict], klasse: str, **filt) -> dict:
    """Je Klasse (und Filter wie n=20, d=100, tau=25): Zahl der Instanzen m (Optimum > 0), mittlere Lücken, D ± Standardfehler, Median von D,
    'gleich' = Zahl mit A gleich B (|D| < 1e-6), 'klein' = Zahl mit D < 2, 'besser' = Zahl mit D >= 1e-6."""
    zz = _gueltig(r for r in zeilen if r["klasse"] == klasse and all(r[k] == v for k, v in filt.items()))
    D = [r["D"] for r in zz]
    mD, se = mittel_se(D)
    return {"m": len(zz), "gA": float(np.mean([r["gA"] for r in zz])), "gB": float(np.mean([r["gB"] for r in zz])), "D": mD, "se": se,
            "median": float(np.median(D)), "gleich": sum(abs(x) < 1e-6 for x in D), "klein": sum(x < RAUSCHEN_PP for x in D),
            "besser": sum(x >= 1e-6 for x in D), "schlechter": sum(x <= -1e-6 for x in D),
            "cvw": float(np.mean([r["cvw"] for r in zz])), "cvr": float(np.mean([r["cvr"] for r in zz]))}


def einordnung(mittel_d: float) -> str:
    """Regel R1: ab 20 Prozentpunkten „wie E“, bis 10 „wie Z“, sonst „dazwischen“."""
    return "wie E" if mittel_d >= 20 else ("wie Z" if mittel_d <= 10 else "dazwischen")


def dosis_monoton(stat: dict, reihe: list[str]) -> bool:
    """Regel R2/R6: das Mittel von D steigt von einer Klasse der Reihe zur nächsten nie um mehr als 2 Standardfehler (der kleineren Gruppe)."""
    for a, b in zip(reihe, reihe[1:]):
        if stat[b]["D"] - stat[a]["D"] > 2 * min(stat[a]["se"], stat[b]["se"]):
            return False
    return True


def spearman_d(zeilen: list[dict], klassen: list[str]) -> dict:
    zz = _gueltig(r for r in zeilen if r["klasse"] in klassen)
    D = [r["D"] for r in zz]
    return {"m": len(zz), "cvw": rang_korrelation(D, [r["cvw"] for r in zz]), "cvr": rang_korrelation(D, [r["cvr"] for r in zz])}


def eingriff(zeilen: list[dict], a: str = "K", b: str = "KP", **filt) -> dict:
    """K gegen KP gepaart (gleiche n, tau, d, idx): Differenz D(K) − D(KP) und Standardfehler; Regel R4."""
    def schluessel(r):
        return (r["n"], r["tau"], r["d"], r["idx"])

    za = {schluessel(r): r for r in _gueltig(zeilen) if r["klasse"] == a and all(r[k] == v for k, v in filt.items())}
    zb = {schluessel(r): r for r in _gueltig(zeilen) if r["klasse"] == b and all(r[k] == v for k, v in filt.items())}
    gemeinsam = sorted(set(za) & set(zb))
    diff = [za[k]["D"] - zb[k]["D"] for k in gemeinsam]
    md, se = mittel_se(diff)
    return {"m": len(gemeinsam), "diff": md, "se": se, "D_a": float(np.mean([za[k]["D"] for k in gemeinsam])), "D_b": float(np.mean([zb[k]["D"] for k in gemeinsam]))}


def regel_r4(d_kp: float, diff: float, se: float) -> str:
    if d_kp <= 10 and diff >= 2 * se:
        return "die Kopplung der Kosten an den Wert ist es"
    if d_kp >= 20:
        return "die Kostenverteilung allein genügt"
    return "gemischt"


def kosten_bericht(daten: dict) -> list[str]:
    zeilen = kosten_zeilen(daten)
    ausgabe = ["", "== 1. je Klasse (n = 10 und 20 gepoolt): Mittel Lücke A, B, D = A − B in Prozentpunkten ± Standardfehler, Median, A = B, D < 2, Einordnung R1 =="]
    stat = {}
    for kl in sorted({r["klasse"] for r in zeilen}, key=lambda k: ["Z", "E", "N", "U3", "U6", "K", "G", "KP", "K0", "K15", "K25"].index(k)):
        s = stat[kl] = klassen_statistik(zeilen, kl)
        ausgabe.append(f"{kl:3s} m={s['m']:3d}: A {s['gA']:6.2f} B {s['gB']:6.2f} D {s['D']:6.2f} ± {s['se']:4.2f} Median {s['median']:6.2f} A=B {s['gleich']:3d} "
                       f"D<2 {s['klein']:3d} B besser {s['besser']:3d} schlechter {s['schlechter']} | cvw {s['cvw']:.3f} cvr {s['cvr']:.3f} -> {einordnung(s['D'])}")
    ausgabe += ["", "== 2. R2 Dosis E, N, U3, U6, Z: " + ("Gewinn sinkt mit der Streuung (gestützt)" if dosis_monoton(stat, ["E", "N", "U3", "U6", "Z"]) else "NICHT monoton")]
    sp = spearman_d(zeilen, ["E", "N", "U3", "U6", "Z", "K", "G"])
    ausgabe += [f"== 3. R3 Spearman über {sp['m']} Instanzen: rho(D, cvw) = {sp['cvw']:.3f}, rho(D, cvr) = {sp['cvr']:.3f}"]
    e = eingriff(zeilen)
    ausgabe += [f"== 4. R4 Eingriff K gegen KP (m = {e['m']}): D(K) {e['D_a']:.2f}, D(KP) {e['D_b']:.2f}, Differenz {e['diff']:.2f} ± {e['se']:.2f} -> {regel_r4(e['D_b'], e['diff'], e['se'])}"]
    ausgabe += ["== 5. R6 Rauschdosis K0, K, K15, K25: " + ("sinkt mit dem Rauschen" if dosis_monoton(stat, ["K0", "K", "K15", "K25"]) else "NICHT monoton")]
    ausgabe += ["", "== 6. nachträglich (nicht vorab festgelegt): K − KP nach Dichte =="]
    for d in (25, 50, 75, 100):
        ed = eingriff(zeilen, d=d)
        ausgabe.append(f"Dichte {d:3d}: D(K) {ed['D_a']:6.2f} D(KP) {ed['D_b']:6.2f} Differenz {ed['diff']:5.2f} ± {ed['se']:4.2f} (m={ed['m']})")
    ausgabe += ["", "== 7. Mittel von D nach Dichte (E, Z) =="]
    for kl in ("E", "Z"):
        ausgabe.append(f"{kl}: " + " | ".join(f"d={d}: {klassen_statistik(zeilen, kl, d=d)['D']:.1f}" for d in (25, 50, 75, 100)))
    alle = _gueltig(zeilen)
    ausgabe += ["", f"B besser/gleich/schlechter als A in {sum(r['D'] >= 1e-6 for r in alle)}/{sum(abs(r['D']) < 1e-6 for r in alle)}/{sum(r['D'] <= -1e-6 for r in alle)} "
                    f"von {len(alle)} Instanzen (Optimum 0 in {len(zeilen) - len(alle)})"]
    return ausgabe


# ------------------------------------------------------------------------------------------------ B5: Heuristiken


def heuristik_zeilen(daten: dict | None = None) -> list[dict]:
    daten = daten or lade("rqk_messung_heuristik")
    return [dict(zip(daten["spalten"], z)) for z in daten["zeilen"]]


def heuristik_statistik(zeilen: list[dict], klasse: str) -> dict:
    """Mittlere Lücke (Optimum − Wert) ÷ Optimum in Prozent von Greedy, lokaler Suche und 20 Zufallsstarts; Zahl der Instanzen, in denen sie das Optimum treffen."""
    zz = [r for r in zeilen if r["klasse"] == klasse and r["opt"] > 0]

    def mittel(k):
        return float(np.mean([100.0 * (r["opt"] - r[k]) / r["opt"] for r in zz]))

    return {"m": len(zz), "greedy": mittel("greedy"), "lokal": mittel("lokal"), "start20": mittel("start20"),
            "trifft_greedy": sum(r["greedy"] == r["opt"] for r in zz), "trifft_lokal": sum(r["lokal"] == r["opt"] for r in zz),
            "trifft_start20": sum(r["start20"] == r["opt"] for r in zz)}


def heuristik_bericht(daten: dict) -> list[str]:
    zeilen = heuristik_zeilen(daten)
    out = ["", "== je Klasse: mittlere Lücke in Prozent (Greedy / lokale Suche / 20 Zufallsstarts) und Zahl der Instanzen mit Wert = Optimum =="]
    for kl in ("Z", "E", "K"):
        s = heuristik_statistik(zeilen, kl)
        out.append(f"{kl} m={s['m']}: Lücke {s['greedy']:.2f} / {s['lokal']:.2f} / {s['start20']:.2f}; trifft das Optimum {s['trifft_greedy']} / {s['trifft_lokal']} / {s['trifft_start20']}")
    return out


# ------------------------------------------------------------------------------------------------ B4: größere Instanzen, gleiches Limit


def gross_zeilen(daten: dict | None = None) -> list[dict]:
    daten = daten or lade("rqk_messung_gross")
    out = []
    for z in daten["zeilen"]:
        r = dict(zip(daten["spalten"], z))
        r["bewiesen_A"], r["bewiesen_B"] = r["stA"] == "optimal", r["stB"] == "optimal"
        r["ref"] = max(r["wertA"], r["wertB"], r["start20"])
        r["bewiesen"] = r["bewiesen_A"] or r["bewiesen_B"]
        r["gA"], r["gB"], r["gZ"] = luecke(r["lpA"], r["ref"]), luecke(r["lpB"], r["ref"]), luecke(r["zb"], r["ref"])
        out.append(r)
    return out


def loeser_verdikt(a_bewiesen: int, b_bewiesen: int) -> str:
    """Vorab festgelegt: ab 2 Instanzen Unterschied „B löst mehr“ bzw. „A löst mehr“, sonst „kein klarer Unterschied“."""
    if b_bewiesen - a_bewiesen >= 2:
        return "B löst mehr"
    if a_bewiesen - b_bewiesen >= 2:
        return "A löst mehr"
    return "kein klarer Unterschied"


def gross_statistik(zeilen: list[dict], klasse: str, tau: int | None = None) -> dict:
    zz = [r for r in zeilen if r["klasse"] == klasse and (tau is None or r["tau"] == tau)]
    a, b = sum(r["bewiesen_A"] for r in zz), sum(r["bewiesen_B"] for r in zz)
    return {"m": len(zz), "A": a, "B": b, "verdikt": loeser_verdikt(a, b), "unbewiesen": sum(not r["bewiesen"] for r in zz),
            "gA": float(np.mean([r["gA"] for r in zz])), "gB": float(np.mean([r["gB"] for r in zz]))}


def gross_bericht(daten: dict) -> list[str]:
    zeilen = gross_zeilen(daten)
    out = ["", f"== je Klasse (Limit {daten['limit']:.0f} s je Form, n = 30, Dichte 100 %; bewiesen = scipy-Status 0): bewiesen A / B von m, Verdikt der Vorabregel =="]
    for kl in ("Z", "E", "K"):
        for tau in (25, 50):
            s = gross_statistik(zeilen, kl, tau)
            out.append(f"{kl} tau {tau}: m={s['m']}, A {s['A']}, B {s['B']} -> {s['verdikt']}; ohne Beweis {s['unbewiesen']}; mittlere Lücke (zur besten gefundenen Lösung) A {s['gA']:.1f} B {s['gB']:.1f}")
        s = gross_statistik(zeilen, kl)
        out.append(f"{kl} beide τ: m={s['m']}, A {s['A']}, B {s['B']} -> {s['verdikt']}")
    return out


# ------------------------------------------------------------------------------------------------ Karte, Zerlegung, Spearman für die Ansichten


KARTE_KLASSEN = ("Z", "E", "N", "U3", "U6", "K", "G", "KP")
DICHTEN = (25, 50, 75, 100)


def karte(zeilen: list[dict], tau: int) -> dict:
    """Je (Klasse, Dichte) bei Budget tau (n = 10 und 20 gepoolt, 16 Instanzen): Mittel von D und „B besser in k von m“."""
    out = {}
    for kl in KARTE_KLASSEN:
        for d in DICHTEN:
            s = klassen_statistik(zeilen, kl, tau=tau, d=d)
            out[(kl, d)] = {"D": s["D"], "besser": s["besser"], "m": s["m"], "gleich": s["gleich"]}
    return out


def zerlegung_zaehlung(zeilen: list[dict], klassen=("Z", "E", "K"), **filt) -> dict:
    """Zerlegungsschranke gegen B: besser / gleich / schlechter als B nach der Lücke (strikt, Toleranz 1e-9) und nach der Rauschregel (ab 2 Prozentpunkten)."""
    zz = _gueltig(r for r in zeilen if r["klasse"] in klassen and all(r[k] == v for k, v in filt.items()))
    d = [r["gB"] - r["gZ"] for r in zz]  # positiv: die Zerlegung ist enger
    return {"m": len(zz), "besser": sum(x > 1e-9 for x in d), "gleich": sum(abs(x) <= 1e-9 for x in d), "schlechter": sum(x < -1e-9 for x in d),
            "klar_besser": sum(x >= RAUSCHEN_PP for x in d), "klar_schlechter": sum(x <= -RAUSCHEN_PP for x in d), "median": float(np.median(d))}


def zerlegung_vorteil(zeilen: list[dict], klasse: str, **filt) -> bool:
    """Das Kriterium „klarer Vorteil“ aus dem Plan (vor der Messung gesetzt): Zerlegung enger als B in der Mehrzahl der Instanzen der Klasse und Median der Differenz mindestens 2 Prozentpunkte."""
    z = zerlegung_zaehlung(zeilen, (klasse,), **filt)
    return z["besser"] > z["m"] / 2 and z["median"] >= RAUSCHEN_PP


def dosis_namen() -> list[str]:
    return ["E", "N", "U3", "U6", "Z"]


def lagrange_statistik(daten: dict | None = None) -> dict:
    """B2: in wie vielen Instanzen die Lagrange-Schranke gleich dem LP-Wert der Standardform war (relative Abweichung höchstens 1e-9) und größte Abweichung."""
    daten = daten or lade("rqk_messung_lagrange")
    zz = [dict(zip(daten["spalten"], z)) for z in daten["zeilen"]]
    return {"m": len(zz), "gleich": sum(r["rel_abw"] <= 1e-9 for r in zz), "max_abw": max(r["rel_abw"] for r in zz)}
