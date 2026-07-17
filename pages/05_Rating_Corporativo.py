"""Módulo 05 — Rating Corporativo · XGBoost multiclase + radar financiero (FUSIÓN)"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout,
    plot_conf, RATING_COLORS, RATING_LABELS,
)
from utils.helpers_credit import (
    gen_corporate_data, build_rating_model,
    RATING_LABELS_CREDIT, RATING_COLORS_CREDIT,
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["credito"]

@st.cache_data(show_spinner="Entrenando clasificador de rating (XGBoost multiclase)…")
def load():
    df = gen_corporate_data(2500)
    return df, *build_rating_model(df)

df, model, scaler, feats, X_te, y_te, y_pred, acc, sv_global, X_te_s = load()

FEAT_LABELS = {
    "debt_to_equity":    "Deuda/Patrimonio (D/E)",
    "return_on_assets":  "Retorno sobre Activos (ROA)",
    "current_ratio":     "Razón Corriente",
    "interest_coverage": "Cobertura de Intereses",
    "net_profit_margin": "Margen Neto",
    "revenue_growth":    "Crecimiento de Ingresos",
}

st.markdown("# 🏢 Rating Corporativo de Crédito")
st.markdown(
    "Clasificador **XGBoost multiclase** que replica la metodología de rating "
    "(AAA / AA / A / BBB) usando ratios financieros fundamentales. "
    "Incluye radar comparativo contra benchmarks del dataset."
)
st.markdown("---")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy global", f"{acc:.3f}", "4 clases")
c2.metric("Empresas en dataset", f"{len(df):,}")
c3.metric("Ratios financieros",  str(len(feats)))
c4.metric("Modelo",             "XGBoost multiclase")

# ── Sección 1: Rating individual ──────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📊 Perfil Financiero de Empresa</div>',
            unsafe_allow_html=True)

with st.form("rating_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        dte = st.slider("Deuda / Patrimonio (D/E)", 0.0, 5.0, 1.2, step=0.05)
        roa = st.slider("ROA", -0.05, 0.20, 0.06, step=0.005, format="%.3f")
    with c2:
        cr  = st.slider("Razón corriente", 0.3, 3.5, 1.4, step=0.05)
        ic  = st.slider("Cobertura de intereses", 0.0, 10.0, 3.5, step=0.25)
    with c3:
        npm = st.slider("Margen neto", -0.10, 0.40, 0.10, step=0.005, format="%.3f")
        rg  = st.slider("Crecimiento de ingresos", -0.15, 0.30, 0.07,
                        step=0.005, format="%.3f")
    submitted = st.form_submit_button("📊 Calcular rating",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "debt_to_equity": dte, "return_on_assets": roa,
        "current_ratio": cr, "interest_coverage": ic,
        "net_profit_margin": npm, "revenue_growth": rg,
    }])
    X_in     = scaler.transform(row[feats])
    probs    = model.predict_proba(X_in)[0]
    pred_cls = int(model.predict(X_in)[0]) + 1   # 1-indexed
    rating   = RATING_LABELS_CREDIT[pred_cls]
    color    = RATING_COLORS_CREDIT[rating]

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:16px;padding:32px;text-align:center'>
          <div style='font-size:3.5rem;font-weight:900;color:{color}'>{rating}</div>
          <div style='font-size:.9rem;color:#94a3b8;margin-top:8px'>Rating asignado</div>
        </div>""", unsafe_allow_html=True)
        rating_desc = {
            "AAA": "Calidad crediticia máxima. Mínimo riesgo de impago.",
            "AA":  "Calidad muy alta. Riesgo de impago muy bajo.",
            "A":   "Calidad alta. Cierta susceptibilidad a condiciones adversas.",
            "BBB": "Adecuado. Sensible a cambios adversos del entorno.",
        }
        st.markdown(f'<div class="info-box" style="margin-top:8px">{rating_desc[rating]}</div>',
                    unsafe_allow_html=True)
    with r2c:
        fig_p = go.Figure(go.Bar(
            x=[RATING_LABELS_CREDIT[i+1] for i in range(4)],
            y=probs,
            marker_color=[RATING_COLORS_CREDIT[RATING_LABELS_CREDIT[i+1]] for i in range(4)],
            text=[f"{p:.1%}" for p in probs], textposition="outside"))
        fig_p.update_layout(
            title="Probabilidad por clase de rating",
            yaxis_range=[0, 1.05], height=290,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44, b=20, l=20, r=20), font=dict(size=11, color="#94a3b8"))
        st.plotly_chart(fig_p, use_container_width=True)
    with r3:
        # ── Radar financiero comparativo (mejora de RiskSuite) ───────────────
        categories = ["D/E (inv.)", "ROA", "Razón corriente",
                      "Int. cobertura", "Margen neto", "Crecimiento"]
        vals_user = [
            1 - min(dte / 5, 1),
            min(max(roa / 0.20, 0), 1),
            min(max(cr  / 3.5, 0), 1),
            min(max(ic  / 10,  0), 1),
            min(max((npm + 0.10) / 0.50, 0), 1),
            min(max((rg  + 0.15) / 0.45, 0), 1),
        ]
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=vals_user + [vals_user[0]],
            theta=categories + [categories[0]],
            fill="toself", fillcolor=hex_to_rgba(color, 0.15),
            line_color=color, name=f"Tu empresa ({rating})"))
        # Benchmark AAA promedio
        aaa_bench = df[df["rating_label"] == "AAA"][feats].mean()
        vals_aaa = [
            1 - min(float(aaa_bench["debt_to_equity"]) / 5, 1),
            min(max(float(aaa_bench["return_on_assets"])  / 0.20, 0), 1),
            min(max(float(aaa_bench["current_ratio"])     / 3.5,  0), 1),
            min(max(float(aaa_bench["interest_coverage"]) / 10,   0), 1),
            min(max((float(aaa_bench["net_profit_margin"]) + 0.10) / 0.50, 0), 1),
            min(max((float(aaa_bench["revenue_growth"])    + 0.15) / 0.45, 0), 1),
        ]
        fig_r.add_trace(go.Scatterpolar(
            r=vals_aaa + [vals_aaa[0]],
            theta=categories + [categories[0]],
            fill="toself", fillcolor=hex_to_rgba(RATING_COLORS_CREDIT["AAA"], 0.08),
            line_color=RATING_COLORS_CREDIT["AAA"],
            line_dash="dash", name="Benchmark AAA"))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Perfil financiero vs benchmark AAA",
            height=320, paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44, b=30, l=30, r=30),
            legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_r, use_container_width=True)

    # Comparativa con benchmarks por rating
    st.markdown("**Comparativa con promedios del dataset:**")
    bench = df.groupby("rating_label")[feats].mean().round(4)
    bench_d = bench.rename(columns={f: FEAT_LABELS.get(f, f) for f in feats})
    user_row = pd.DataFrame([{
        "Deuda/Patrimonio (D/E)": dte,
        "Retorno sobre Activos (ROA)": roa,
        "Razón Corriente": cr,
        "Cobertura de Intereses": ic,
        "Margen Neto": npm,
        "Crecimiento de Ingresos": rg,
    }], index=["Tu empresa"])
    comparison = pd.concat([bench_d.reindex(["AAA","AA","A","BBB"]), user_row])
    st.dataframe(
        comparison.style
        
        
        .format("{:.4f}"), use_container_width=True)

# ── Sección 2: Rendimiento ────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📐 Rendimiento del Clasificador</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔢 Matriz de Confusión", "🧠 SHAP Global", "📊 Distribución"])
with tab1:
    fig_cm = plot_conf(y_te, y_pred, labels=["AAA","AA","A","BBB"])
    st.plotly_chart(fig_cm, use_container_width=True)
    st.markdown('<div class="info-box">Los errores adyacentes (AA→A) son menos graves que saltos largos (AAA→BBB). Deben concentrarse cerca de la diagonal.</div>',
                unsafe_allow_html=True)
with tab2:
    sv_arr = np.array(sv_global)
    # Multiclase: (n, features, 4) → mean over classes
    if sv_arr.ndim == 3:
        shap_mean = np.abs(sv_arr).mean(axis=(0, 2))
    else:
        shap_mean = np.abs(sv_arr).mean(axis=0)
    fig_shap = go.Figure(go.Bar(
        x=shap_mean,
        y=[FEAT_LABELS.get(f, f) for f in feats],
        orientation="h", marker_color=COLOR,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig_shap.update_layout(
        title="Importancia SHAP Global — Rating Corporativo",
        xaxis_title="|SHAP promedio|",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=200, r=20))
    st.plotly_chart(fig_shap, use_container_width=True)
with tab3:
    dist = df["rating_label"].value_counts().reindex(["AAA","AA","A","BBB"])
    fig_d = go.Figure(go.Bar(
        x=dist.index, y=dist.values,
        marker_color=[RATING_COLORS_CREDIT[k] for k in dist.index],
        text=dist.values, textposition="outside"))
    fig_d.update_layout(title="Distribución de Ratings",
        xaxis_title="Rating", yaxis_title="Empresas",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=50, r=20))
    st.plotly_chart(fig_d, use_container_width=True)
