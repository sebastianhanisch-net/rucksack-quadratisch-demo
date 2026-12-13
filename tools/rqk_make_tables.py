"""Alle Messungen (außer n = 30, plattformabhängig) neu rechnen oder gegen die eingefrorenen Dateien unter daten/ prüfen.

Aufruf: python.exe -X utf8 -B tools/rqk_make_tables.py [--check] < /dev/null
Ohne --check werden daten/rqk_messung_{kosten,lagrange,heuristik}.* und daten/rqk_voreinstellungen.* neu geschrieben, mit --check nur verglichen (Abweichung = Exit-Code 1).
Die Messung zu n = 30 (tools/rqk_mess_gross.py, mit Zeitlimit und Löser) hat absichtlich keinen --check: Zeiten und Löserstände hängen vom Rechner ab."""

import subprocess
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
SKRIPTE = ["rqk_mess_kosten.py", "rqk_mess_lagrange.py", "rqk_mess_heuristik.py", "rqk_preset_seeds.py"]


def main() -> int:
    extra = ["--check"] if "--check" in sys.argv[1:] else []
    schlecht = 0
    for name in SKRIPTE:
        print(f"== {name} {' '.join(extra)}", flush=True)
        r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(HIER / name), *extra], stdin=subprocess.DEVNULL, cwd=HIER.parent)
        schlecht += r.returncode != 0
    print("ALLES GLEICH" if not schlecht else f"{schlecht} Skript(e) mit Abweichung")
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
