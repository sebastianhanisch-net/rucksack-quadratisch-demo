# Quadratischer Rucksack mit Synergien: wann braucht die Linearisierung eine Verstärkung? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-rucksack-quadratisch-demo.streamlit.app/)** (noch nicht deployt; die Adresse steht fest, die Seite ist erst nach dem Deploy erreichbar)

Stück 4 der Linie „Rucksack-Familie“ für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die anderen Stücke der Linie heißen `rucksack-core-demo`,
`rucksack-mehrdimensional-demo`, `rucksack-mehrfachauswahl-demo` und `teilsumme-gitter-demo`; sie sind hier nicht verlinkt. Hier geht es um **n Maßnahmen** (alle erfunden) mit
einem **Eigenwert** je Maßnahme und einer **Synergie** je Paar (Zusatznutzen nur, wenn beide gewählt sind) bei einem **Budget**: Gesucht ist die Auswahl mit dem größten Nutzen
(quadratischer Rucksack). Die Demo vergleicht zwei Linearisierungen, die Lagrange-Schranke, den Schnitt (Min-Cut) ohne Rucksackzeile, eine selbst gebaute Zerlegungsschranke und
einfache Heuristiken. Repository: `github.com/sebastianhanisch-net/rucksack-quadratisch-demo`; App-Adresse `sebastianhanisch-rucksack-quadratisch-demo`. Alle Instanzen sind erfunden.

## Kernfrage und Kernbotschaft

**Wann braucht die übliche Linearisierung eine Verstärkung?** Die übliche Linearisierung (Standardform A) überschätzt den erreichbaren Nutzen im Mittel stark, wenn die Kosten gleich oder fast
gleich sind oder mit dem Nutzen der Maßnahme wachsen (mittlere Lücke von A 59,1 bis 71,7 % in den Klassen E, N, K), vor allem bei dichten Synergien; die verstärkte Form (B) nimmt davon im Mittel
etwa 70 bis 73 % weg (Mittel von D ÷ mittlere Lücke von A). In 128 erfundenen Instanzen je Klasse (10 und 20 Maßnahmen, nur Synergien ab 0; Mittel über Dichte 25 bis 100 % und Budget 25 und 50 %)
liegt die Lücke von A im Mittel 41 bis 51 Prozentpunkte über der von B. Bei unabhängig zufälligen Kosten 1 bis 50 sind es nur 4,81 ± 0,72, bei mit dem Nutzen fallenden
Kosten 1,32 ± 0,25: dort bringt die verstärkte Form im Mittel nur wenig; die Lücke von A selbst bleibt dort bei 13,2 bzw. 9,8 %. Warum es so ist, ist nicht geklärt: weder die Streuung der Kosten noch ihre Kopplung an den Nutzen erklärt es allein.
„B ist nie schwächer als A“ folgt aus dem Aufbau (B enthält alle Zeilen von A), keine Messung. Eine einfache zweite Schranke (Zerlegung je Maßnahme) war bei 10 Maßnahmen in 79 von
192 Instanzen der Klassen Z, E, K enger als B, bei 20 in 1 von 192.

## Modell

* **Aufgabe:** n Maßnahmen, Eigenwert p_ii ≥ 0, Synergie p_ij ≥ 0 (i < j) nur, wenn beide gewählt sind, Kosten w_i (ganze Zahlen), Budget C. Maximiere f(x) = Σ p_ii x_i + Σ p_ij x_i x_j über x ∈ {0,1}ⁿ mit Σ w_i x_i ≤ C.
* **Standardform A:** je Paar mit Synergie eine Variable y_ij ≈ x_i x_j mit y_ij ≤ x_i, y_ij ≤ x_j und der Rucksackzeile; ohne Ganzzahligkeit („LP-Relaxation“) eine Obergrenze.
* **Verstärkte Form B** (üblich nach Billionnet und Calmels 1996; Stufe G, am Original zu prüfen): A plus je Maßnahme i die Zeile Σ_{j≠i} w_j y_ij ≤ (C − w_i) x_i. Sie gilt für jede zulässige ganzzahlige Auswahl.
* **Lücke** = (Schranke − Optimum) ÷ Optimum in Prozent; **D** = Lücke A − Lücke B in Prozentpunkten, gepaart je Instanz. Das Optimum ist bis n = 20 durch Aufzählung aller 2ⁿ Auswahlen bewiesen.
* **Lagrange-Schranke:** φ(λ) = λ · C + max_S [f(S) − λ · w(S)]; ohne Rucksackzeile ist das innere Maximum bei Synergien ≥ 0 ein Min-Cut (Picard 1976, nur über die README von `projektauswahl-demo` bekannt, am Original zu prüfen).
* **Zerlegungsschranke** (eigene Vereinfachung, nicht das Verfahren von Caprara, Pisinger und Toth): u_i = bester Teilrucksack über die Synergien von i bei Budget C − w_i, q_i = p_ii + u_i ÷ 2; die Schranke ist der beste 0/1-Rucksack mit den Werten q_i.
* **Kostenklassen** (eigene Erfindung der Demo): Z (1 bis 50 unabhängig vom Nutzen), E (alle 10), N (9 bis 11), U3 (7 bis 13), U6 (4 bis 16), K (Kosten ≈ 50 · Nutzen der Maßnahme ÷ größter Nutzen ± 5), KP (die Kosten von K zufällig auf die Maßnahmen verteilt), G (Kosten fallen mit dem Nutzen).

## Methodik

Alle Instanzen kommen aus einem eigenen Generator (SplitMix64, `rqk_rng.py` als Kopie des gemeinsamen Moduls von `rucksack-core-demo`); der Zufallsstrom einer Instanz hängt an
(Basis, n, Dichte, Klassenkennung, Budget, Index). Mess-Seeds beginnen bei 100000 (Kosten, Heuristiken, Lagrange: Basis 100400; n = 30: Basis 100430), Abstimm-Seeds der Voreinstellungen
bei 9000. Entscheidungsregeln stehen vor dem Lauf im Kopf der Messskripte unter `tools/`. Rauschregel: Unterschiede unter 2 Prozentpunkten gelten als „kein klarer Unterschied“.
Das ganzzahlige Vergleichsmodell läuft mit HiGHS (`mip_rel_gap = 0`; „bewiesen“ nur bei Status Optimum), zusätzlich CP-SAT mit einem Arbeiter als zweites Verfahren. Zeiten sind Hinweise, nie Messgrößen.

## Befunde (gemessen, keine Behauptungen)

### B1: Kostenstruktur

Raster: Kostenklassen × Budget 25 und 50 % × Dichte 25, 50, 75, 100 % × n = 10 und 20, je Zelle 8 Instanzen; 1408 Instanzen, je Klasse 128 (`daten/rqk_messung_kosten.json`, Basis 100400).
D = Lücke A − Lücke B in Prozentpunkten, Mittel ± Standardfehler; Einordnung vorab: „wie E“ ab D = 20, „wie Z“ bis 10.

| Kosten | D | A = B in | Einordnung |
|---|---|---|---|
| E: alle 10 | 43,63 ± 4,11 | 16 | wie E |
| N: 9 bis 11 | 41,09 ± 4,12 | 16 | wie E |
| U3: 7 bis 13 | 29,07 ± 2,67 | 18 | wie E |
| U6: 4 bis 16 | 13,44 ± 1,47 | 17 | dazwischen |
| Z: 1 bis 50 unabhängig | 4,81 ± 0,72 | 33 | wie Z |
| K: wachsen mit dem Nutzen | 51,10 ± 3,91 | 3 | wie E |
| G: fallen mit dem Nutzen | 1,32 ± 0,25 | 58 | wie Z |

B besser, gleich und schlechter als A in 1208, 200 und 0 von 1408 Instanzen; das Optimum war in keiner Instanz 0. Von E über N, U3 und U6 bis Z fällt das Mittel von D von Schritt zu Schritt, ohne dass ein Anstieg über 2 Standardfehler vorkommt (Regel R2, vorab); E gegen N ist nicht unterscheidbar. Zur
Dichte: D wächst bei E, N und K mit der Dichte (E 8,0 / 23,7 / 61,1 / 81,7), bei Z bleibt es klein: 2,1 / 3,8 / 7,2 / 6,2 (Dichte 25 / 50 / 75 / 100 %), zwischen 75 und 100 % kein weiterer Anstieg. Gegenlage: bei Z mit Dichte 25 % ist A gleich B in 21 von 32 Instanzen, bei E mit Dichte 25 % in 14 von 32.

**Ursache, nicht isoliert.** Die Streuung der Kosten (Standardabweichung ÷ Mittel) allein erklärt es nicht: K hat 0,30, zwischen U3 (0,19; D 29,07) und U6 (0,36; D 13,44), und doch D = 51,10.
Eingriff mit gleichen Paarwerten: KP (die Kosten von K zufällig neu verteilt, gleiche Kostenverteilung) hat D = 32,64 gegen 51,10 für K, gepaart je Instanz Differenz 18,46 ± 1,54 Prozentpunkte
(m = 128). Mit mehr Rauschen in der Kopplung sinkt D: K0 53,58, K 51,10, K15 35,69, K25 21,94. Die vorab gesetzte Regel R4 („D(KP) ≥ 20: die Kostenverteilung allein genügt“) liefert formal
„die Kostenverteilung allein genügt“. Das war zu grob: nachträglich nach Dichte geschichtet (nicht vorab festgelegt) ist K − KP bei Dichte 25 / 50 / 75 / 100 % gleich 14,31 / 19,99 / 21,12 / 18,42, also
in jeder Schicht deutlich über 0. Beides wirkt: die Kostenverteilung (KP liegt weit über Z) und die Kopplung der Kosten an den Nutzen (K liegt weit über KP); welcher Anteil woher kommt, ist nicht getrennt.
Rangkorrelation (Spearman) von D mit der Streuung der Kosten −0,48 und mit der Streuung von „Nutzen je Kosten“ −0,73 (896 Instanzen der Klassen E, N, U3, U6, Z, K, G): eine Korrelation, kein Beleg für eine Ursache.

### B2: Lagrange und Schnitt

Raster n = 10 und 14, Klassen Z, E, K, 108 Instanzen (Basis 100400), das innere Maximum über alle Teilmengen aufgezählt. Die Lagrange-Schranke war gleich dem LP-Wert der Standardform in 108 von 108
Instanzen (größte relative Abweichung 8,49e-16); der Schnitt ohne Rucksackzeile traf den aufgezählten Wert in 324 von 324 Preisen. „Lagrange = Standardform“ ist ein Satz (Geoffrion, Stufe G, am Original zu prüfen), die Messung prüft die Rechnung.
Er gilt nur für Synergien ab 0: das Gegenbeispiel mit Synergie −5 (Eigenwerte 3 und 3) hat das Optimum 3, das Schnittmodell meldet 6; es kennt nur Synergien ab 0 und lässt die Strafe weg.

### B3: Zerlegungsschranke

Zerlegung gegen B, strikt enger (Raster wie B1, Klassen Z, E, K, 192 Instanzen je n): bei n = 10 in 79 von 192, bei n = 20 in 1 von 192; weiter als B in 113 bzw. 191. Mit der Rauschregel (ab 2 Prozentpunkten) klar enger in 70 bzw. 0, klar weiter in 109 bzw. 188.
Das vorab gesetzte Kriterium „klarer Vorteil“ (enger als B in der Mehrzahl der Instanzen einer Klasse, Median mindestens 2 Prozentpunkte darunter) ist für keine der Klassen Z, E, K erfüllt. Nachträglich (Zelle nach einem ersten Lauf gesucht)
bei n = 10, Dichte 100 %, Budget 25 %: enger als B in 8 von 8 (E), 8 von 8 (K) und 4 von 8 (Z) Instanzen, bei Budget 50 % in 0 (E), 1 (K) und 4 (Z) von 8. In dieser Messung hilft die Zerlegung fast nur bei 10 Maßnahmen und Budget 25 %: n = 10 bei Budget 25 % in 70 von 96 und bei Budget 50 % in 9 von 96 Instanzen der Klassen Z, E, K, bei n = 20 in 1 von 192; warum, ist nicht untersucht.

### B4: Größere Instanzen und Löser (n = 30)

Je Klasse Z, E, K und Budget 25 und 50 % 3 Instanzen, Dichte 100 % (Basis 100430), HiGHS mit **gleichem Limit von 20 s** für A und B (`daten/rqk_messung_gross.json`); „bewiesen“ heißt Status Optimum. Vorab: ab 2 Instanzen Unterschied „B löst mehr“ bzw. „A löst mehr“.
Die Anzahl bewiesener Instanzen gilt für diesen Rechner und das 20-s-Limit (die Lösungszeiten hängen von Rechner und Last ab); die Messung hat keinen `--check`. Z: A 6 und B 6 von 6 bewiesen (kein klarer Unterschied). E: A 0, B 6 von 6 (B löst mehr). K: A 0, B 5 von 6 (B löst mehr). Eine K-Instanz blieb für beide ohne Beweis (Referenz: beste gefundene Lösung, die Lücke ist dort eine Obergrenze).
Mittlere Lücke zur besten gefundenen Lösung bei Budget 25 %: A 3,2 (Z), 187,8 (E), 161,3 (K); B 1,3 (Z), 23,9 (E), 16,0 (K). Die Zerlegung war bei n = 30 in 3 von 18 Instanzen enger als B. Die Zeiten stehen in der Datei als Hinweis, in den Tests nur als Band. Das zweite Verfahren (CP-SAT, ein Arbeiter, 15 s) wurde an den ersten 6 bewiesenen Instanzen versucht: bei den 3 Z-Instanzen mit Budget 25 % gleicher Wert, bei den 3 E-Instanzen mit Budget 25 % lieferte es in 15 s keine Lösung. Die übrigen Instanzen blieben ohne zweites Verfahren.

### B5: Heuristiken

Dieselben Instanzen wie B1, Klassen Z, E, K (je 128). Mittlere Lücke Greedy / lokale Suche / 20 Zufallsstarts: Z 6,94 / 4,34 / 0,72; E 5,31 / 2,31 / 0,00; K 6,27 / 3,30 / 0,12. Das Optimum treffen Greedy, lokale Suche und 20 Zufallsstarts in Z 59 / 96 / 111, in E 48 / 87 / 128, in K 35 / 61 / 120 von je 128 Instanzen.
Greedy bleibt bei 0, wenn alle Eigenwerte 0 sind (Voreinstellung „Kein Eigenwert“).

## Befunde und Korrekturen gegenüber dem Plan

* Zerlegung gegen B: der Plan nannte 75 von 192 bei n = 10 und 3 von 192 bei n = 20; die Neumessung mit neuem Zufallsstrom ergibt 79 von 192 bzw. 1 von 192 (Raster ohne n = 30 und 40). Die Aussage „hilft fast nur bei kleinem n“ bleibt (Zahlen je Budget in B3).
* Heuristiken: der Plan nannte (älteres Raster n = 10 bis 40) Lücken 5,37 / 2,97 / 1,03 (Z), 5,03 / 2,21 / 0,00 (E), 8,05 / 4,34 / 0,59 (K); die Neumessung ergibt die Werte in B5. Der Plan-Satz „20 Zufallsstarts finden das Optimum“ bleibt ungeschrieben: in Z sind es 111 von 128.
* n = 30 bei Budget 50 % und 20 s für beide Formen: der Plan nannte für E „A 0, B 2 von 3“ und für K „beide 0 von 3“; die Neumessung (andere Instanzen) ergibt E: A 0, B 3 von 3 und K: A 0, B 2 von 3. Die Aussage „B löst mehr“ gilt hier also für E und K, nicht nur für E; für Z bleibt „kein klarer Unterschied“.
* n = 40 wurde nicht neu gemessen; Aussagen gelten für n ≤ 30.
* Die Regel R4 gibt formal „die Kostenverteilung allein genügt“; die Darstellung oben bleibt bei „nicht isoliert“, weil die nachträgliche Schichtung K − KP in jeder Dichte über 0 zeigt (Begründung dort).

## Ehrliche Grenzen

* Nur Synergien ab 0; mit negativen ist die Linearisierung ungültig und der Schnitt kein Min-Cut (Gegenbeispiel in der App).
* n ≤ 20 live, n = 30 eingefroren mit je 3 Instanzen je Zelle: Zellen nie einzeln als Regel lesen. n > 30 ist nicht gemessen.
* Die Kostenklasse K (Kosten wachsen mit dem Nutzen) ist eine einzelne, selbst erfundene Kopplungsform; andere Kopplungen, andere Budgets als 25 und 50 % und echte Instanzen sind nicht gemessen.
* Die Ursache des Kosteneffekts ist nicht isoliert (B1).
* Die Zerlegungsschranke ist eine eigene Vereinfachung; die Voreinstellungen „Zerlegungsschranke“ wurden nach einem ersten Lauf der Abstimm-Seeds gewählt (nachträglich gesucht).
* Literatur (Gallo, Hammer und Simeone 1980; Billionnet und Calmels 1996; Geoffrion; Picard 1976; Caprara, Pisinger und Toth 1999; Pisinger 2007) ist nur als Name aus Kurzfassungen und Suchtreffern bekannt und vor einer Veröffentlichung am Original zu prüfen; aus Pisinger 2007 (Übersichtsarbeit) wird keine Aussage über Graphenklassen abgeleitet.
* Nicht im Browser angesehen (kein Hover, kein Zoom der Diagramme geprüft); nicht unter Linux oder in der Cloud gelaufen.

## Verifikation

* Optimum: Aufzählung gegen eine reine Python-Schleife (30 Instanzen, n ≤ 12), gegen das ganzzahlige Modell (HiGHS, `mip_rel_gap = 0`, n = 18) und gegen CP-SAT mit einem Arbeiter (n = 18).
* Schranken: Optimum ≤ LP B ≤ LP A, Optimum ≤ Zerlegung, Lagrange gleich LP A in 20 weiteren Instanzen, Min-Cut gleich Aufzählung.
* Handbeispiel mit sieben Maßnahmen von Hand gerechnet (`tests/test_handbeispiel.py`), Mini-Instanz mit vier Maßnahmen (`tests/conftest.py`).
* Jede Zahl dieser README steht in `tests/test_claims.py`; die Rohdaten unter `daten/` sind eingefroren und werden mit `tools/rqk_make_tables.py --check` neu gerechnet.

## Tests

259 Tests (`pytest tests/`).

## Dateistruktur

* `app.py` – Oberfläche; `rqk_constants.py`, `rqk_presets.py`, `rqk_layout.py`, `modul_frisch.py` – Grenzen, Voreinstellungen, Kopf, Neuladen der Hilfsmodule.
* `rqk_instanzen.py` (Generator), `rqk_modell.py` (LP A und B), `rqk_exakt.py` (Aufzählung, Prüfer), `rqk_schranken.py` (Zerlegung, Lagrange, Min-Cut), `rqk_heuristik.py`, `rqk_evaluation.py` (Analyse, Verdikte), `rqk_befunde.py` (Befunde aus den Rohdaten), `rqk_visualization.py`.
* `rqk_rng.py`, `rqk_dp.py` – Kopien der gemeinsamen Module von `rucksack-core-demo` (nur das Präfix ist ersetzt).
* `tools/` – Messskripte (`rqk_mess_*.py`), `rqk_preset_seeds.py`, `rqk_make_tables.py`; `daten/` – Rohdaten und Berichte; `tests/` – Tests.

## Bewusst nicht umgesetzt

* Negative Synergien (Max-Cut-Verfahren) und Graphenstruktur der Synergien.
* n > 30, mehrere Budgetzeilen, echte Instanzen.
* Eigene Branch-and-Bound-Verfahren: als exaktes Verfahren dienen die Aufzählung (n ≤ 20) und HiGHS.

## Urheberschaft

Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; geprüft wird automatisiert (Tests, Orakel) und mit Stichproben.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

In der Streamlit-Cloud ist Python 3.14 vorgesehen (noch nicht deployt).

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy (HiGHS); die Gegenprobe mit CP-SAT (OR-Tools) läuft nur in den Tests.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
