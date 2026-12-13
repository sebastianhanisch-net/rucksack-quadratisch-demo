"""Plotly-Figuren (alle Achsen fest, fixedrange). Keine Streamlit-Aufrufe, damit die Figuren einzeln testbar sind."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import rqk_constants as C
from rqk_schranken import symmetrisch


def _fest(fig: go.Figure, hoehe: int = 360) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def build_instanz(P: np.ndarray, w: np.ndarray, auswahl) -> go.Figure:
    """Links die Matrix der Werte (Diagonale = Eigenwert, außerhalb = Synergie), rechts die Kosten; die gewählten Maßnahmen tragen ein Häkchen und die Farbe der Auswahl."""
    n = len(w)
    wahl = set(int(i) for i in auswahl)
    namen = [f"M{i + 1}{' ✓' if i in wahl else ''}" for i in range(n)]
    z = symmetrisch(P) + np.diag(np.diag(P))
    fig = make_subplots(rows=1, cols=2, column_widths=[0.72, 0.28], shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Eigenwert (Diagonale) und Synergie", "Kosten"))
    fig.add_trace(go.Heatmap(z=z, x=namen, y=namen, colorscale="Blues", zmin=0, showscale=False,
                             hovertemplate="%{y} und %{x}: %{z}<extra></extra>"), row=1, col=1)
    farben = [C.COLOR_CHOSEN if i in wahl else C.COLOR_OTHER for i in range(n)]
    fig.add_trace(go.Bar(x=[int(v) for v in w], y=namen, orientation="h", marker_color=farben, showlegend=False,
                         hovertemplate="%{y}: Kosten %{x}<extra></extra>"), row=1, col=2)
    fig.update_yaxes(autorange="reversed")
    return _fest(fig, max(360, 22 * n + 120))


def build_luecken(opt: float, werte: dict) -> go.Figure:
    """Balken der Lücken in Prozent über dem bewiesenen Optimum: werte = {Name: Schranke}."""
    namen = list(werte)
    luecken = [100.0 * (v - opt) / opt if opt > 0 else 0.0 for v in werte.values()]
    farben = {"Standardform A": C.COLOR_A, "Verstärkt B": C.COLOR_B, "Zerlegung": C.COLOR_Z}
    fig = go.Figure(go.Bar(x=namen, y=luecken, marker_color=[farben.get(nm, "#888") for nm in namen],
                           text=[f"{v:.1f} %".replace(".", ",") for v in luecken], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="Lücke über dem Optimum in %", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return _fest(fig, 320)


def build_karte(statistik: dict, klassen: list[str], dichten: tuple) -> go.Figure:
    """Karte: je Kostenklasse und Dichte das Mittel von D (Lücke A minus Lücke B, Prozentpunkte) und „B besser in k von m“. statistik[(klasse, dichte)] = {D, besser, m}."""
    z = [[statistik[(kl, d)]["D"] for d in dichten] for kl in klassen]
    text = [[f"{statistik[(kl, d)]['D']:.1f}".replace(".", ",") + f"<br>{statistik[(kl, d)]['besser']} von {statistik[(kl, d)]['m']}" for d in dichten] for kl in klassen]
    fig = go.Figure(go.Heatmap(z=z, x=[f"{d} %" for d in dichten], y=klassen, text=text, texttemplate="%{text}", colorscale="YlOrRd", zmin=0,
                               colorbar=dict(title="D", thickness=12), hovertemplate="Klasse %{y}, Dichte %{x}: D %{z:.1f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Kostenklasse")
    fig.update_xaxes(title="Dichte (Anteil der Paare mit Synergie)")
    return _fest(fig, 80 + 48 * len(klassen))


def build_dosis(namen: list[str], mittel: list[float], se: list[float], markiert: tuple = ()) -> go.Figure:
    """Balken: Mittel von D je Klasse mit Standardfehler."""
    farben = [C.COLOR_A if nm in markiert else C.COLOR_B for nm in namen]
    fig = go.Figure(go.Bar(x=namen, y=mittel, error_y=dict(type="data", array=se, visible=True), marker_color=farben,
                           text=[f"{m:.1f}".replace(".", ",") for m in mittel], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="D = Lücke A − Lücke B (Prozentpunkte)", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return _fest(fig, 330)


def build_lagrange(lams: np.ndarray, phi: np.ndarray, lam_stern: float, l_stern: float, opt: float, lp_b: float | None = None) -> go.Figure:
    """Kurve φ(λ) = λ·C + max_S [f(S) − λ·w(S)] mit ihrem Minimum, dem Optimum und (falls gegeben) dem LP-Wert der verstärkten Form."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lams, y=phi, mode="lines", name="φ(λ)", line=dict(color=C.COLOR_A)))
    fig.add_trace(go.Scatter(x=[lam_stern], y=[l_stern], mode="markers", name="Minimum λ*", marker=dict(size=11, color=C.COLOR_A, symbol="diamond")))
    fig.add_hline(y=opt, line_dash="dash", line_color=C.COLOR_OPT, annotation_text="Optimum", annotation_position="bottom right")
    if lp_b is not None:
        fig.add_hline(y=lp_b, line_dash="dot", line_color=C.COLOR_B, annotation_text="LP verstärkt (B)", annotation_position="top right")
    fig.update_xaxes(title="Preis λ je Kosteneinheit")
    fig.update_yaxes(title="Schranke", rangemode="tozero")
    return _fest(fig, 340)


def build_werte(opt: int, werte: dict) -> go.Figure:
    """Balken der Zielwerte der Heuristiken neben dem bewiesenen Optimum."""
    namen = list(werte) + ["Optimum"]
    ys = list(werte.values()) + [opt]
    fig = go.Figure(go.Bar(x=namen, y=ys, marker_color=[C.COLOR_B] * len(werte) + [C.COLOR_OPT], text=[str(v) for v in ys], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="Zielwert", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return _fest(fig, 320)
