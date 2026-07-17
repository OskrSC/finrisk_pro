"""Módulo 07 — Pricing de Pólizas de Seguros · XGBoost Regressor + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import shap as _shap

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS,
    hex_to_rgba, base_layout, extract_shap_local,
    plot_shap_bar,
)
from utils.helpers_insurtech import (
    gen_insurance_data, build_pricing_model,
    HEALTH_MAP, COVERAGE_MAP, SMOKER_MAP,
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["insurtech"]

@st.cache_data(show_spinner="Entrenando motor de pricing (XGBoost)…")
def load():
    df = gen_insurance_data(4000)
    return df, *build_pricing_model(df)

df, model, scaler, feats, X_te, y_te, y_pred, mae, mape, r2, sv_global, X_te_s = load()

FEAT_LABELS = {
    "age": "Edad", "bmi": "IMC", "dependents": "Dependientes",
    "health_enc": "Estado de salud", "coverage_enc": "Tipo cobertura",
    "smoker_enc": "Tabaquismo", "prev_claims": "Siniestros previos",
    "region_enc": "Región",
}
REGION_ENC = {"Norte": 0, "Centro": 1, "Sur": 2, "CDMX": 3}

st.markdown("# 💰 Pricing de Pólizas de Seguros")
st.markdown(
    "Motor de cotización actuarial con **XGBoost Regressor + SHAP**. "
    "Estima la prima mensual óptima y desglosa el impacto de cada factor de riesgo."
)
st.markdown("---")

c1, c2, c3, c4 = st.columns(4)
c1.metric("R² del modelo",        f"{r2:.3f}")
c2.metric("Error absoluto medio", f"${mae:,.0f}", "MAE prima mensual")
c3.metric("Error porcentual",     f"{mape:.1%}", "MAPE")
c4.metric("Prima media dataset",  f"${df['premium'].mean():,.0f}")

# ── Sección 1: Cotizador ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🧮 Cotizador Individual</div>',
            unsafe_allow_html=True)

with st.form("pricing_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age        = st.slider("Edad del asegurado", 18, 75, 38)
        bmi        = st.slider("IMC (Índice de Masa Corporal)", 16.0, 50.0, 26.0, step=0.5)
        dependents = st.slider("Dependientes económicos", 0, 5, 1)
    with c2:
        health     = st.selectbox("Estado de salud", list(HEALTH_MAP.keys()))
        coverage   = st.selectbox("Tipo de cobertura", list(COVERAGE_MAP.keys()))
        smoker     = st.selectbox("Hábito tabáquico", list(SMOKER_MAP.keys()))
    with c3:
        prev_claims= st.slider("Siniestros previos (últimos 3 años)", 0, 6, 0)
        region     = st.selectbox("Región", list(REGION_ENC.keys()))
    submitted = st.form_submit_button("💰 Calcular prima mensual",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "age": age, "bmi": bmi, "dependents": dependents,
        "health_enc":   HEALTH_MAP[health],
        "coverage_enc": COVERAGE_MAP[coverage],
        "smoker_enc":   SMOKER_MAP[smoker],
        "prev_claims":  prev_claims,
        "region_enc":   REGION_ENC[region],
    }])
    X_in    = scaler.transform(row[feats])
    premium = float(model.predict(X_in)[0])
    lo, hi  = premium * (1 - mape), premium * (1 + mape)

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = np.array(sv_raw).reshape(-1) if np.array(sv_raw).ndim <= 2 \
             else extract_shap_local(sv_raw)

    color = (COLORS["danger"]  if premium > 15000 else
             COLORS["warning"] if premium > 8000  else COLORS["success"])

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.08)};border:2px solid {color};
             border-radius:14px;padding:22px;text-align:center'>
          <div style='font-size:.8rem;color:#94a3b8;font-weight:600'>PRIMA MENSUAL ESTIMADA</div>
          <div style='font-size:1.9rem;font-weight:800;color:{color};margin:6px 0'>
            ${premium:,.0f}
          </div>
          <div style='font-size:.78rem;color:#94a3b8'>
            Rango: ${lo:,.0f} – ${hi:,.0f}
          </div>
        </div>""", unsafe_allow_html=True)
        st.metric("Prima anual estimada",      f"${premium*12:,.0f}")
        st.metric("Precio por día",            f"${premium/30:,.0f}")
        zone_avg = df.loc[df["region"] == region, "premium"].mean()
        st.metric("vs. media de la región",    f"${zone_avg:,.0f}",
                  f"{(premium/zone_avg-1):+.1%}")
    with r2c:
        # Tabla de factores de riesgo
        risk_factors = []
        if SMOKER_MAP[smoker] > 0:
            risk_factors.append(("🚬 Tabaquismo", smoker, COLORS["danger"]))
        if HEALTH_MAP[health] > 1:
            risk_factors.append(("🏥 Salud", health, COLORS["warning"]))
        if prev_claims >= 2:
            risk_factors.append(("📋 Siniestros", f"{prev_claims} siniestros", COLORS["danger"]))
        if bmi > 30:
            risk_factors.append(("⚖️ IMC elevado", f"{bmi:.1f}", COLORS["warning"]))
        if not risk_factors:
            risk_factors.append(("✅ Perfil bajo riesgo", "Sin alertas", COLORS["success"]))
        for icon, val, c in risk_factors:
            st.markdown(f"""
            <div style='background:{hex_to_rgba(c,.08)};border-left:3px solid {c};
                 border-radius:6px;padding:6px 10px;margin:4px 0;font-size:13px'>
              <b>{icon}:</b> {val}
            </div>""", unsafe_allow_html=True)
    with r3:
        contrib = [(FEAT_LABELS.get(feats[i], feats[i]), float(sv_f[i]))
                   for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        labels  = [c[0] for c in contrib]
        vals    = [c[1] for c in contrib]
        bcolors = [COLORS["danger"] if v > 0 else COLORS["success"] for v in vals]
        fig_l = go.Figure(go.Bar(
            x=vals, y=labels, orientation="h", marker_color=bcolors,
            hovertemplate="%{y}: %{x:+,.0f}<extra></extra>"))
        fig_l.update_layout(
            title="Componentes de la prima (SHAP)<br>"
                  "<sup>Rojo = encarece · Verde = abarata</sup>",
            xaxis_title="Contribución ($)",
            height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=52, b=20, l=140, r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Sección 2: Rendimiento del modelo ────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">📊 Rendimiento del Modelo</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎯 Predicho vs Real", "🧠 SHAP Global", "📉 Distribución de errores"])
with tab1:
    fig_sc = go.Figure()
    fig_sc.add_trace(go.Scatter(x=y_te, y=y_pred, mode="markers",
        marker=dict(color=COLOR, opacity=0.45, size=5),
        hovertemplate="Real: $%{x:,.0f}<br>Predicho: $%{y:,.0f}<extra></extra>"))
    mn, mx = float(y_te.min()), float(y_te.max())
    fig_sc.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
        line=dict(color=COLORS["danger"], dash="dash"), name="Perfecta"))
    fig_sc.update_layout(title=f"Prima Predicha vs Real (R²={r2:.3f})",
        xaxis_title="Prima real ($)", yaxis_title="Prima predicha ($)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_sc, use_container_width=True)
with tab2:
    st.plotly_chart(plot_shap_bar(sv_global, feats,
                                  title="Importancia SHAP Global — Pricing",
                                  color=COLOR), use_container_width=True)
    st.markdown('<div class="info-box">Tabaquismo, historial de siniestros y estado de salud suelen ser los predictores de mayor peso en modelos actuariales.</div>',
                unsafe_allow_html=True)
with tab3:
    errors = y_te - y_pred
    fig_err = go.Figure(go.Histogram(x=errors, nbinsx=40,
                                      marker_color=COLOR, opacity=0.8))
    fig_err.add_vline(x=0, line_dash="dash", line_color="#e2e8f0")
    fig_err.update_layout(title="Distribución de Errores (Real − Predicho)",
        xaxis_title="Error ($)", yaxis_title="Frecuencia",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_err, use_container_width=True)

# ── Sección 3: Explorador ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🗂️ Explorador del Portafolio</div>',
            unsafe_allow_html=True)

fc1, fc2, fc3 = st.columns(3)
reg_f = fc1.multiselect("Región", df["region"].unique().tolist(),
                         default=df["region"].unique().tolist())
cov_f = fc2.multiselect("Cobertura", df["coverage_type"].unique().tolist(),
                         default=df["coverage_type"].unique().tolist())
smk_f = fc3.multiselect("Tabaquismo", df["smoker_status"].unique().tolist(),
                         default=df["smoker_status"].unique().tolist())

filt = df[df["region"].isin(reg_f) & df["coverage_type"].isin(cov_f)
          & df["smoker_status"].isin(smk_f)]

ca, cb = st.columns(2)
with ca:
    grp = filt.groupby("region")["premium"].mean().reset_index()
    fig_bar = go.Figure(go.Bar(x=grp["region"], y=grp["premium"],
        marker_color=COLOR,
        text=[f"${v:,.0f}" for v in grp["premium"]], textposition="outside"))
    fig_bar.update_layout(title="Prima Promedio por Región",
        yaxis_title="Prima ($)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_bar, use_container_width=True)
with cb:
    fig_box = px.box(filt, x="health_status", y="premium", color="smoker_status",
        color_discrete_map={"No fumador": COLORS["success"],
                            "Exfumador":  COLORS["warning"],
                            "Fumador":    COLORS["danger"]},
        title="Prima por Estado de Salud y Tabaquismo")
    fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_box, use_container_width=True)

k1, k2 = st.columns(2)
k1.metric("Pólizas filtradas", f"{len(filt):,}")
k2.metric("Prima promedio filtro", f"${filt['premium'].mean():,.0f}" if len(filt) else "N/A")
