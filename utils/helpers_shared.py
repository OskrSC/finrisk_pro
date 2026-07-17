"""
utils/helpers_shared.py — FinRisk Pro
======================================
Capa compartida única para los 14 módulos de FinRisk Pro.
Incluye: paleta de colores, utilidades de color, layout base Plotly,
y todas las gráficas reutilizables.

Decisiones de diseño:
  - hex_to_rgba(): versión del credit_risk_app (maneja rgba() entrante sin explotar)
  - extract_shap_local(): versión robusta que maneja list/2D/3D
  - plot_*(): nombres unificados — plot_roc, plot_pr, plot_conf, plot_shap_bar,
              plot_shap_local, plot_gauge
  - base_layout(): nombre público (era _base_layout en credit_risk_app,
                   base_layout en risksuite — se elige el nombre público explícito)
  - Paleta: colores neutros de riesgo (verde/amarillo/rojo) universales;
            colores de grupo (azul=Crédito, violeta=InsurTech, cian=Macro)
            definidos como sub-paletas para uso opcional por cada dominio.
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
    confusion_matrix,
)

SEED = 42

# ── Paleta unificada ──────────────────────────────────────────────────────────
# Colores base (universales a los 3 grupos)
COLORS = {
    # Semáforo de riesgo — idéntico en todos los módulos
    "success":  "#16a34a",
    "warning":  "#d97706",
    "danger":   "#dc2626",
    # Neutral
    "neutral":  "#64748b",
    # Fondos
    "bg":       "#f8fafc",
    "grid":     "rgba(0,0,0,0.04)",
}

# Sub-paletas por grupo temático (para headers, borders, etc.)
GROUP_COLORS = {
    "credito":    "#2563eb",   # Azul   — Crédito y Riesgo Bancario
    "insurtech":  "#7c3aed",   # Violeta — InsurTech / Seguros
    "macro":      "#0891b2",   # Cian   — Macro & Regulación
}

# Colores de nivel de riesgo (5 niveles) — usados por múltiples módulos
RISK_LEVEL_COLORS = {
    "Muy Bajo": "#059669",
    "Bajo":     "#16a34a",
    "Medio":    "#d97706",
    "Alto":     "#ea580c",
    "Muy Alto": "#dc2626",
}

# Colores de rating corporativo — usados por módulo de Rating y Quiebra
RATING_COLORS = {
    "AAA": "#16a34a",
    "AA":  "#0ea5e9",
    "A":   "#d97706",
    "BBB": "#dc2626",
}
RATING_LABELS = {1: "AAA", 2: "AA", 3: "A", 4: "BBB"}

# ── Utilidades de color ───────────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 0.12) -> str:
    """
    Convierte #rrggbb → rgba(r,g,b,alpha).

    Plotly rechaza hex de 8 dígitos (#rrggbbaa). Esta función produce
    el formato rgba() que Plotly acepta en fillcolor, marker_color, etc.

    Si el valor ya es rgba() o rgb() (p.ej. COLORS["grid"]), lo devuelve
    sin modificar — evita el ValueError que ocurría en risksuite cuando
    se pasaba 'rgba(0,0,0,0.04)' a int().
    """
    if hex_color.startswith("rgba") or hex_color.startswith("rgb"):
        return hex_color
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return hex_color          # fallback seguro para valores inesperados
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def risk_label(prob: float,
               thresholds: tuple = (0.20, 0.40, 0.60, 0.80)) -> str:
    """
    Convierte una probabilidad [0,1] a etiqueta de riesgo de 5 niveles.
    Thresholds definen los cortes: (muy_bajo, bajo, medio, alto).
    """
    if prob < thresholds[0]: return "Muy Bajo"
    if prob < thresholds[1]: return "Bajo"
    if prob < thresholds[2]: return "Medio"
    if prob < thresholds[3]: return "Alto"
    return "Muy Alto"


def prob_to_score(prob: float, lo: int = 300, hi: int = 850) -> int:
    """
    Convierte probabilidad de riesgo a score entero tipo FICO (relación inversa).
    prob=0 → score=hi, prob=1 → score=lo
    """
    return int(hi - prob * (hi - lo))


# ── SHAP: extracción robusta ──────────────────────────────────────────────────
def extract_shap_local(sv_raw, idx: int = 0, cls: int = 1) -> np.ndarray:
    """
    Extrae vector 1D de SHAP values para un sample y la clase positiva.

    Maneja las tres formas que devuelven distintas versiones de shap + sklearn:
      - list  [class0_arr, class1_arr]   → versiones antiguas de shap/sklearn
      - ndarray (n, features)            → XGBoost, LightGBM (binario)
      - ndarray (n, features, classes)   → RandomForest sklearn moderno

    Esta es la versión definitiva que corrige el bug
    "only 0-dimensional arrays can be converted to Python scalars"
    detectado en credit_risk_app Parte 3.
    """
    if isinstance(sv_raw, list):
        arr = np.array(sv_raw[cls])
    else:
        arr = np.array(sv_raw)

    if arr.ndim == 3:
        return arr[idx, :, cls]   # (n, features, classes) → RandomForest
    if arr.ndim == 2:
        return arr[idx]            # (n, features) → XGBoost/LightGBM
    return arr.reshape(-1)         # ya es 1D


# ── Layout base Plotly ────────────────────────────────────────────────────────
def base_layout(**kwargs) -> dict:
    """
    Devuelve kwargs de layout comunes para go.Figure.update_layout().

    Usa fondo transparente (rgba(0,0,0,0)) para que los gráficos funcionen
    correctamente tanto con tema claro como oscuro de Streamlit.
    El texto de ejes se fuerza a un gris legible en ambos temas.
    """
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",   # transparente — hereda el tema de Streamlit
        plot_bgcolor="rgba(0,0,0,0)",    # transparente — hereda el tema de Streamlit
        font=dict(family="Inter, sans-serif", size=12, color="#e2e8f0"),
        margin=dict(t=44, b=44, l=60, r=24),
        xaxis=dict(
            gridcolor="rgba(148,163,184,0.20)",
            zeroline=False,
            tickfont=dict(color="#94a3b8"),
            title_font=dict(color="#94a3b8"),
        ),
        yaxis=dict(
            gridcolor="rgba(148,163,184,0.20)",
            zeroline=False,
            tickfont=dict(color="#94a3b8"),
            title_font=dict(color="#94a3b8"),
        ),
        title_font=dict(color="#e2e8f0"),
        **kwargs,
    )


# ── Gráficas reutilizables ────────────────────────────────────────────────────
def plot_roc(y_true, y_prob, title: str = "Curva ROC") -> go.Figure:
    """
    Curva ROC con AUC. Normaliza inputs a numpy puro para evitar el
    ValueError de sklearn con pandas Series de índice no contiguo.
    """
    yt = np.array(y_true, dtype=int)
    yp = np.array(y_prob, dtype=float)
    fpr, tpr, _ = roc_curve(yt, yp)
    auc = roc_auc_score(yt, yp)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines",
        name=f"Modelo (AUC={auc:.3f})",
        line=dict(color=GROUP_COLORS["credito"], width=2.5)))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Aleatorio (0.50)",
        line=dict(color=COLORS["neutral"], dash="dash", width=1.5)))
    fig.update_layout(
        title=title,
        xaxis_title="Tasa de Falsos Positivos",
        yaxis_title="Tasa de Verdaderos Positivos",
        legend=dict(x=0.55, y=0.10, font=dict(color="#94a3b8")),
        **base_layout())
    return fig


def plot_pr(y_true, y_prob, title: str = "Precisión-Recall") -> go.Figure:
    """
    Curva Precisión-Recall con Average Precision.
    Más informativa que ROC para datasets desbalanceados.
    """
    yt = np.array(y_true, dtype=int)
    yp = np.array(y_prob, dtype=float)
    prec, rec, _ = precision_recall_curve(yt, yp)
    ap   = average_precision_score(yt, yp)
    base = float(yt.mean())

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rec, y=prec, mode="lines",
        name=f"Modelo (AP={ap:.3f})",
        line=dict(color=COLORS["success"], width=2.5)))
    fig.add_hline(
        y=base, line_dash="dash", line_color=COLORS["neutral"],
        annotation_text=f"Baseline={base:.2f}")
    fig.update_layout(
        title=title,
        xaxis_title="Recall", yaxis_title="Precisión",
        legend=dict(x=0.55, y=0.85, font=dict(color="#94a3b8")),
        **base_layout())
    return fig


def plot_conf(y_true, y_pred,
              labels: list[str] | None = None) -> go.Figure:
    """
    Matriz de confusión como heatmap Plotly.
    Normaliza inputs a numpy int para evitar el ValueError de tipos mixtos.
    """
    yt = np.array(y_true, dtype=int)
    yp = np.array(y_pred, dtype=int)
    cm = confusion_matrix(yt, yp)
    labels = labels or [str(i) for i in sorted(set(yt))]

    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0, "#eff6ff"], [1, "#1d4ed8"]],
        text=cm, texttemplate="%{text}",
        hovertemplate="Real: %{y}<br>Predicho: %{x}<br>n=%{z}<extra></extra>"))
    fig.update_layout(
        title="Matriz de Confusión",
        xaxis_title="Predicho", yaxis_title="Real",
        **base_layout())
    return fig


def plot_shap_bar(shap_values,
                  feature_names: list[str],
                  max_features: int = 10,
                  title: str = "Importancia SHAP",
                  color: str | None = None) -> go.Figure:
    """
    Barras horizontales de importancia SHAP global (|mean SHAP|).

    Maneja tensores 3D (RandomForest sklearn moderno) sin explotar:
      - ndarray (n, features)         → directo
      - ndarray (n, features, classes) → toma slice de clase positiva [:,:,1]
      - list [class0, class1]         → toma class1
    """
    sv = np.array(shap_values)
    if isinstance(shap_values, list):
        sv = np.array(shap_values[1])
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    mean_abs = np.abs(sv).mean(axis=0)
    idx      = np.argsort(mean_abs)[-max_features:]
    bar_color = color or GROUP_COLORS["credito"]

    fig = go.Figure(go.Bar(
        x=mean_abs[idx],
        y=[feature_names[i].replace("_", " ").title() for i in idx],
        orientation="h",
        marker_color=bar_color,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_layout(
        title=title,
        xaxis_title="|SHAP promedio|",
        **base_layout())
    return fig


def plot_shap_local(shap_vec: np.ndarray,
                    feature_names: list[str],
                    title: str = "Contribuciones SHAP") -> go.Figure:
    """
    Barras horizontales de contribuciones SHAP para un sample individual.
    Rojo = aumenta riesgo, Verde = reduce riesgo.
    """
    contrib = [
        (feature_names[i].replace("_", " ").title(), float(shap_vec[i]))
        for i in range(len(feature_names))
    ]
    contrib.sort(key=lambda x: abs(x[1]), reverse=True)
    labels  = [c[0] for c in contrib[:10]]
    vals    = [c[1] for c in contrib[:10]]
    colors  = [COLORS["danger"] if v > 0 else COLORS["success"] for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=colors,
        hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
    fig.update_layout(
        title=title + "<br><sup>Rojo = aumenta riesgo · Verde = reduce riesgo</sup>",
        xaxis_title="Valor SHAP",
        **base_layout())
    return fig


def plot_gauge(value: float,
               title: str = "Score",
               max_val: float = 100) -> go.Figure:
    """
    Indicador de aguja (gauge) para scores y probabilidades.
    Color automático según posición relativa en el rango.
    """
    pct   = value / max_val
    color = (COLORS["danger"]  if pct < 0.35 else
             COLORS["warning"] if pct < 0.65 else
             COLORS["success"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": f"/{max_val:.0f}" if max_val != 100 else "",
                "font": {"color": "#e2e8f0", "size": 28}},
        title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
        gauge={
            "axis": {
                "range": [0, max_val],
                "tickcolor": "#94a3b8",
                "tickfont": {"color": "#94a3b8", "size": 10},
            },
            "bar":   {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(30,41,59,0.6)",
            "bordercolor": "rgba(148,163,184,0.20)",
            "steps": [
                {"range": [0,              max_val * 0.35], "color": "rgba(220,38,38,0.15)"},
                {"range": [max_val * 0.35, max_val * 0.65], "color": "rgba(217,119,6,0.12)"},
                {"range": [max_val * 0.65, max_val],        "color": "rgba(22,163,74,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#e2e8f0", "width": 3},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=36, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"))
    return fig


# ── CSS global compartido (inyectar en cada página con st.markdown) ───────────
GLOBAL_CSS = """
<style>
/* Sidebar oscuro profesional */
[data-testid="stSidebar"] { background: #0f172a; }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] p { color: #94a3b8 !important; }

/* Metric cards — fondo semitransparente que funciona en tema oscuro */
[data-testid="stMetric"] {
    background: rgba(30,41,59,0.60);
    border: 1px solid rgba(148,163,184,0.20);
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #94a3b8 !important; font-weight: 600; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; color: #e2e8f0 !important; }
[data-testid="stMetricDelta"]  { font-size: 0.75rem; }

/* Títulos de sección con borde izquierdo de color — tema oscuro */
.section-title {
    font-size: 1.05rem; font-weight: 700; color: #e2e8f0 !important;
    border-left: 4px solid #2563eb; padding-left: 12px;
    margin: 1.5rem 0 1rem;
}
/* Variantes de color por grupo */
.section-title-insurtech { border-left-color: #7c3aed !important; }
.section-title-macro      { border-left-color: #0891b2 !important; }
.section-title-danger     { border-left-color: #dc2626 !important; }
.section-title-success    { border-left-color: #16a34a !important; }

/* Cajas informativas — adaptadas para tema oscuro */
.info-box    { background:rgba(37,99,235,0.15); border:1px solid rgba(147,197,253,0.30);
               border-radius:10px; padding:11px 15px; font-size:13px;
               color:#93c5fd !important; margin:8px 0; }
.warn-box    { background:rgba(217,119,6,0.15); border:1px solid rgba(253,212,100,0.30);
               border-radius:10px; padding:11px 15px; font-size:13px;
               color:#fcd34d !important; margin:8px 0; }
.danger-box  { background:rgba(220,38,38,0.15); border:1px solid rgba(252,165,165,0.30);
               border-radius:10px; padding:11px 15px; font-size:13px;
               color:#fca5a5 !important; margin:8px 0; }
.success-box { background:rgba(22,163,74,0.15); border:1px solid rgba(134,239,172,0.30);
               border-radius:10px; padding:11px 15px; font-size:13px;
               color:#86efac !important; margin:8px 0; }
</style>
"""
