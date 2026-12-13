"""Voreinstellungen (Presets) nachrechnen und ihren Zufalls-Seed nach einer Vorabregel wählen.

Je Preset die Zelle (n, Dichte, Klasse, τ, Eigenwerte) × die 20 Abstimm-Seeds 9000 bis 9019 (getrennt von den Mess-Seeds ab 100000): Verdikt-Kategorie je Seed
(rqk_evaluation.kategorie_*), Zählung je Kategorie. VORAB FESTGELEGT: Der Titel eines Presets (rqk_constants.PRESET_ERWARTUNG) darf nur behaupten, was in mindestens
11 von 20 Seeds der Zelle gilt; der Seed des Presets ist der kleinste Abstimm-Seed mit der erwarteten Kategorie. Erfüllt eine Zelle das nicht, ist das ein Fehler
(das Preset wird neu gewählt, nicht der Titel zurechtgesucht). Zellen, die erst nach einem ersten Lauf gewählt wurden, stehen in der README als nachträglich gesucht.
Aufruf: python.exe -X utf8 -B tools/rqk_preset_seeds.py [--check] < /dev/null
"""

import sys
from collections import Counter

from rqk_mess_basis import Pruefer, lade, speichere

import rqk_constants as C
import rqk_evaluation as EV


def kategorie(art: str, a: EV.Analysis) -> str:
    if art == "form":
        return EV.kategorie_form(a.opt, a.luecke_a, a.luecke_b)
    if art == "zerlegung":
        return EV.kategorie_zerlegung(a.opt, a.luecke_b, a.luecke_z)
    h = EV.heuristik_ergebnis(a)
    return EV.kategorie_heuristik(a.opt, h["greedy"], h["lokal"], h["start20"])


def berechne(log=print):
    pruefer = Pruefer(log)
    out = {}
    for name, pre in C.PRESETS.items():
        art, erwartet = C.PRESET_ERWARTUNG[name]
        zaehl, erster = Counter(), {}
        mittel_a, mittel_b, mittel_z = [], [], []
        for seed in C.ABSTIMM_SEEDS:
            a = EV.analyse(EV.Settings(pre["n"], pre["dichte"], pre["klasse"], pre["tau"], pre["eigen0"], seed))
            pruefer.pruefe(not EV.pruefe_ergebnis(a), f"{name} Seed {seed}: {EV.pruefe_ergebnis(a)}")
            k = kategorie(art, a)
            zaehl[k] += 1
            erster.setdefault(k, seed)
            if a.opt > 0:
                mittel_a.append(a.luecke_a), mittel_b.append(a.luecke_b), mittel_z.append(a.luecke_z)
        haeufigste = zaehl.most_common(1)[0][0]
        pruefer.pruefe(zaehl[erwartet] >= 11, f"{name}: erwartete Kategorie {erwartet!r} nur in {zaehl[erwartet]} von 20 Seeds ({dict(zaehl)})")
        out[name] = {"art": art, "erwartet": erwartet, "zaehlung": dict(zaehl), "haeufigste": haeufigste, "seed": erster.get(erwartet),
                     "mittel_luecke_a": sum(mittel_a) / len(mittel_a), "mittel_luecke_b": sum(mittel_b) / len(mittel_b), "mittel_luecke_z": sum(mittel_z) / len(mittel_z)}
        log(f"{name}: {art}, erwartet {erwartet!r}: {dict(zaehl)}; Preset-Seed {erster.get(erwartet)} (Preset in rqk_constants: {pre['seed']})")
    return out, pruefer


def main():
    daten, pruefer = berechne()
    for name, d in daten.items():
        pruefer.pruefe(d["seed"] == C.PRESETS[name]["seed"], f"{name}: Seed {d['seed']} nach der Regel, aber {C.PRESETS[name]['seed']} in rqk_constants")
    if "--check" in sys.argv:
        alt = lade("rqk_voreinstellungen")
        pruefer.pruefe(all(alt[k]["zaehlung"] == v["zaehlung"] and alt[k]["seed"] == v["seed"] for k, v in daten.items()), "daten/rqk_voreinstellungen.json weicht ab")
    else:
        speichere("rqk_voreinstellungen", daten, [f"{k}: {v['zaehlung']} -> Seed {v['seed']}" for k, v in daten.items()] + [pruefer.fertig()])
    print(pruefer.fertig())
    sys.exit(1 if pruefer.fehler else 0)


if __name__ == "__main__":
    main()
