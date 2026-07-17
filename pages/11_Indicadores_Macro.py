"""Módulo 11 — Indicadores Macroeconómicos · XGBoost con lag temporal + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import shap as _shap
from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout,
    extract_shap_local, plot_shap_bar,
)
from utils.helpers_macro import gen_economic_data, build_gdp_model, MACRO_LABELS

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["macro"]

@st.cache_data(show_spinner="Entrenando modelo de proyección de PIB…")
def load():
    df = gen_economic_data(600)
    return df, *build_gdp_model(df)

df, model, scaler, lag_feats, raw_feats, df_lag, X_te, y_te, y_pred, mae, r2, sv_global, X_te_s = load()

st.markdown("# 📈 Predicción de Indicadores Macroeconómicos")
st.markdown(
    "**XGBoost con lag de 1 mes** proyecta el crecimiento del PIB usando inflación, "
    "desempleo, tasa de interés e índices de confianza — sin look-ahead bias."
)
st.markdown("---")

naive_mae = float(np.abs(y_te - y_te.mean()).mean())
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² del modelo",         f"{r2:.3f}")
c2.metric("MAE del modelo",        f"{mae:.3f}pp")
c3.metric("MAE ingenuo (baseline)",f"{naive_mae:.3f}pp")
c4.metric("Mejora vs baseline",    f"{(naive_mae-mae)/naive_mae:.1%}")

st.markdown('<div class="warn-box">⚠️ La predicción macroeconómica a 1 mes es inherentemente difícil. '
            'Este modelo supera consistentemente un baseline ingenuo (predecir la media).</div>',
            unsafe_allow_html=True)

# ── Serie histórica ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">📉 Serie Histórica</div>',
            unsafe_allow_html=True)

ind_sel = st.multiselect("Indicadores a graficar", list(MACRO_LABELS.keys()),
    default=["gdp_growth","inflation","unemployment"],
    format_func=lambda x: MACRO_LABELS[x])

if ind_sel:
    palette = [COLOR, COLORS["danger"], COLORS["warning"],
               COLORS["success"], COLORS["neutral"], "#7c3aed"]
    fig_hist = go.Figure()
    for i, ind in enumerate(ind_sel):
        fig_hist.add_trace(go.Scatter(
            x=df["date"], y=df[ind], mode="lines",
            name=MACRO_LABELS[ind],
            line=dict(color=palette[i % len(palette)], width=1.8)))
    fig_hist.update_layout(title="Evolución Histórica (datos sintéticos, 1975–2024)",
        xaxis_title="Fecha", yaxis_title="Valor",
        legend=dict(orientation="h", y=-0.18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=60, l=60, r=24))
    st.plotly_chart(fig_hist, use_container_width=True)

# ── Proyección con escenario ─────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">🔮 Proyección del Próximo Mes</div>',
            unsafe_allow_html=True)

with st.form("gdp_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        inflation = st.slider("Inflación (%)", 0.1, 12.0, 3.5, step=0.1)
        unemploy  = st.slider("Desempleo (%)", 1.5, 15.0, 5.0, step=0.1)
    with c2:
        interest  = st.slider("Tasa de interés (%)", 0.1, 15.0, 5.0, step=0.1)
        ism       = st.slider("Índice ISM", 30.0, 70.0, 52.0, step=0.5)
    with c3:
        conf      = st.slider("Confianza del consumidor", 50.0, 145.0, 100.0, step=1.0)
    submitted = st.form_submit_button("🔮 Proyectar PIB", use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "lag_inflation": inflation, "lag_unemployment": unemploy,
        "lag_interest_rate": interest, "lag_ism_index": ism,
        "lag_consumer_conf": conf,
    }])
    X_in     = scaler.transform(row[lag_feats])
    gdp_pred = float(model.predict(X_in)[0])

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = np.array(sv_raw).reshape(-1) if np.array(sv_raw).ndim <= 2 \
             else extract_shap_local(sv_raw)

    color = (COLORS["danger"]  if gdp_pred < 0   else
             COLORS["warning"] if gdp_pred < 1.5 else COLORS["success"])
    label = ("🔴 Contracción" if gdp_pred < 0 else
             "🟡 Crecimiento débil" if gdp_pred < 1.5 else "🟢 Crecimiento saludable")

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:24px;text-align:center'>
          <div style='font-size:.8rem;color:#94a3b8;font-weight:600'>PIB PROYECTADO (próx. mes)</div>
          <div style='font-size:2.2rem;font-weight:800;color:{color};margin:8px 0'>{gdp_pred:+.2f}%</div>
          <div style='font-size:.85rem;color:{color}'>{label}</div>
        </div>""", unsafe_allow_html=True)
        st.metric("Margen de error (MAE)", f"±{mae:.2f}pp")
    with r2c:
        st.metric("vs. promedio histórico", f"{df['gdp_growth'].mean():.2f}%",
                  f"{gdp_pred - df['gdp_growth'].mean():+.2f}pp")
        recession = "Alto" if gdp_pred < 0 else "Medio" if gdp_pred < 1 else "Bajo"
        st.metric("Riesgo de recesión", recession)
    with r3:
        lag_labels = {f"lag_{k}": v for k, v in MACRO_LABELS.items()}
        contrib = [(lag_labels.get(lag_feats[i], lag_feats[i]), float(sv_f[i]))
                   for i in range(len(lag_feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        fig_l = go.Figure(go.Bar(
            x=[c[1] for c in contrib], y=[c[0] for c in contrib], orientation="h",
            marker_color=[COLORS["success"] if v[1] > 0 else COLORS["danger"] for v in contrib]))
        fig_l.update_layout(title="Drivers de la proyección (SHAP)",
            height=290, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=44,b=20,l=160,r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Predicho vs real ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">🎯 Predicho vs Real (test temporal)</div>',
            unsafe_allow_html=True)

test_dates = df_lag["date"].iloc[-len(y_te):]
fig_pred = go.Figure()
fig_pred.add_trace(go.Scatter(x=test_dates, y=y_te, mode="lines+markers",
    name="PIB real", line=dict(color=COLORS["neutral"], width=2)))
fig_pred.add_trace(go.Scatter(x=test_dates, y=y_pred, mode="lines+markers",
    name="PIB predicho", line=dict(color=COLOR, width=2, dash="dash")))
fig_pred.update_layout(title=f"Predicción Fuera de Muestra (R²={r2:.3f})",
    xaxis_title="Fecha", yaxis_title="PIB (%)",
    legend=dict(orientation="h", y=-0.18),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=44, b=60, l=60, r=24))
st.plotly_chart(fig_pred, use_container_width=True)
st.markdown('<div class="info-box">Split temporal estricto 80/20 sin shuffle — el test siempre es el 20% más reciente, nunca mezclado con entrenamiento.</div>',
            unsafe_allow_html=True)
