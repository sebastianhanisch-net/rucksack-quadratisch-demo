"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Komplexität am Regler-Maximum (n = 20): Aufzählung 2^n = 1,05 Mio. Auswahlen (vektorisiert, Arrays aus 8 MB), LP A und B mit n + 190 Variablen,
Zerlegung je Maßnahme n Rucksack-DP über das Budget, Lagrange-Hülle aus den 2^n Auswahlen, Schnitt mit n + 190 + 2 Knoten, 20 Zufallsstarts der lokalen Suche
mit O(n²) je Zug. Messung am Maximum: siehe README, Abschnitt Rechenzeit.
"""

N_MIN, N_MAX, DEFAULT_N = 8, 20, 16
DICHTEN = (25, 50, 75, 100)            # gemessene Dichten (Prozent der Paare und Eigenwerte ungleich 0)
TAUS = (25, 50)                        # gemessene Budgets (Prozent der Kostensumme)
DEFAULT_DICHTE, DEFAULT_TAU = 75, 25
DEFAULT_KLASSE = "E"
SEED_MAX, DEFAULT_SEED = 999999, 9000  # Voreinstellungs-Seeds liegen im Abstimm-Bereich 9000 bis 9019, Mess-Seeds der README ab 100000
ABSTIMM_SEEDS = tuple(range(9000, 9020))
PREIS_SCHRITTE = 60                    # Stützstellen der Lagrange-Kurve
KARDINALITAET_N_MAX = 30

COLOR_A = "#C0504D"        # Standardform
COLOR_B = "#2F6B65"        # verstärkte Form
COLOR_Z = "#8E6BBE"        # Zerlegungsschranke
COLOR_OPT = "#222222"
COLOR_CHOSEN = "#2F6B65"
COLOR_OTHER = "rgba(150,150,150,0.55)"

# Presets: Schlüssel n, dichte, klasse, tau, eigen0, seed (der Seed je Preset wird in tools/rqk_preset_seeds.py nach der Vorabregel bestimmt und per Test geprüft)
PRESETS = {
    "Standardform schwach (gleiche Kosten)": {"n": 16, "dichte": 75, "klasse": "E", "tau": 25, "eigen0": False, "seed": 9000},
    "Gegenlage: Standardform genügt": {"n": 16, "dichte": 25, "klasse": "Z", "tau": 50, "eigen0": False, "seed": 9000},
    "Kosten wachsen mit dem Nutzen": {"n": 16, "dichte": 50, "klasse": "K", "tau": 25, "eigen0": False, "seed": 9000},
    "Zerlegungsschranke: hilft nicht": {"n": 20, "dichte": 50, "klasse": "Z", "tau": 50, "eigen0": False, "seed": 9000},
    "Zerlegungsschranke: hilft": {"n": 10, "dichte": 100, "klasse": "E", "tau": 25, "eigen0": False, "seed": 9000},
    "Kein Eigenwert (Greedy-Falle)": {"n": 14, "dichte": 50, "klasse": "Z", "tau": 50, "eigen0": True, "seed": 9000},
}
PRESET_HELP = {
    "Standardform schwach (gleiche Kosten)": "Alle Maßnahmen kosten gleich viel, viele Synergien: die Standardform überschätzt den erreichbaren Nutzen stark, die verstärkte Form schließt einen Teil der Lücke.",
    "Gegenlage: Standardform genügt": "Kosten 1 bis 50 unabhängig vom Nutzen, wenige Synergien (Dichte 25 %): Standardform und verstärkte Form liefern hier dieselbe Schranke "
                                      "(in 18 von 20 Zufalls-Seeds dieser Einstellung, in den anderen 2 kein klarer Unterschied; in den Messdaten bei Z mit Dichte 25 % in 21 von 32 Instanzen).",
    "Kosten wachsen mit dem Nutzen": "Maßnahmen mit großem Nutzen sind teuer: die Standardform ist weit vom Optimum entfernt, die verstärkte Form schließt einen Teil der Lücke.",
    "Zerlegungsschranke: hilft nicht": "Die selbst gebaute Zerlegungsschranke ist hier schlechter als die verstärkte Form (20 Maßnahmen, halbes Budget).",
    "Zerlegungsschranke: hilft": "Wenige Maßnahmen, kleines Budget, gleiche Kosten: die Zerlegungsschranke ist hier besser als die verstärkte Form.",
    "Kein Eigenwert (Greedy-Falle)": "Alle Eigenwerte sind 0: nur Paare bringen Nutzen, der Greedy-Start findet nichts.",
}

# Was der Titel eines Presets behauptet: (Art des Verdikts, Kategorie). Der Titel darf nur behaupten, was in mindestens 11 von 20 Abstimm-Seeds der Zelle gilt;
# der Seed des Presets ist der kleinste Seed dieser Kategorie (tools/rqk_preset_seeds.py, geprüft in tests/test_presets.py).
PRESET_ERWARTUNG = {
    "Standardform schwach (gleiche Kosten)": ("form", "B schließt einen Teil"),
    "Gegenlage: Standardform genügt": ("form", "A und B gleich"),
    "Kosten wachsen mit dem Nutzen": ("form", "B schließt einen Teil"),
    "Zerlegungsschranke: hilft nicht": ("zerlegung", "B besser"),
    "Zerlegungsschranke: hilft": ("zerlegung", "Zerlegung besser"),
    "Kein Eigenwert (Greedy-Falle)": ("heuristik", "Greedy bleibt bei 0"),
}

# Handbeispiel: sieben erfundene Maßnahmen (Eigenwert auf der Diagonale, Synergie darüber), zwei Kostenvektoren; Gegenbeispiel mit negativer Synergie
HANDBEISPIEL_P = (
    (0, 6, 8, 7, 0, 0, 4),
    (0, 6, 5, 1, 9, 7, 2),
    (0, 0, 3, 2, 4, 7, 9),
    (0, 0, 0, 4, 0, 8, 4),
    (0, 0, 0, 0, 3, 3, 7),
    (0, 0, 0, 0, 0, 2, 1),
    (0, 0, 0, 0, 0, 0, 1),
)
HANDBEISPIEL_KOSTEN = {
    "gleiche Kosten (alle 1), Budget 3": ((1, 1, 1, 1, 1, 1, 1), 3),
    "Kosten 1, 2, 2, 3, 3, 4, 5, Budget 8": ((1, 2, 2, 3, 3, 4, 5), 8),
}
GEGENBEISPIEL_P = ((3, -5, 0), (0, 3, 0), (0, 0, 0))   # zwei Maßnahmen mit Eigenwert 3 und Synergie −5; die dritte ist leer
PREIS_FAKTOREN = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # Preis λ als Vielfaches von λ*
