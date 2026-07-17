"""Módulo 13 — Alerta Temprana de Crisis · GradientBoosting + SMOTE + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import shap as _shap
from sklearn.metrics import precision_score, recall_score, f1_score
from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba,
    extract_shap_local, plot_roc, plot_pr, plot_conf, plot_shap_bar,
)
from utils.helpers_macro import gen_crisis_data, build_crisis_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["macro"]

@st.cache_data(show_spinner="Entrenando sistema de alerta temprana…")
def load():
    df = gen_crisis_data(2500)
    return df, *build_crisis_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

FEAT_LABELS = {
    "interest_rate":"Tasa de interés","inflation":"Inflación","unemployment":"Desempleo",
    "stock_return":"Retorno bursátil","credit_spread":"Spread de crédito",
    "housing_price_chg":"Δ precios vivienda","m2_growth":"Crecimiento M2",
}

st.markdown("# 🚨 Sistema de Alerta Temprana de Crisis")
st.markdown("**GradientBoosting + SMOTE** identifica condiciones macroeconómicas que preceden una crisis sistémica.")
st.markdown("---")
c1,c2,c3,c4 = st.columns(4)
c1.metric("AUC-ROC", f"{auc:.3f}"); c2.metric("Tasa de crisis", f"{df['crisis'].mean():.1%}")
c3.metric("Observaciones", f"{len(df):,}"); c4.metric("Indicadores", str(len(feats)))

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#dc2626">🌡️ Termómetro de Riesgo Sistémico</div>', unsafe_allow_html=True)

with st.form("crisis_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        interest = st.slider("Tasa de interés (%)", 0.1, 15.0, 5.0, step=0.1)
        inflation= st.slider("Inflación (%)", 0.1, 20.0, 3.0, step=0.1)
        unemploy = st.slider("Desempleo (%)", 1.0, 20.0, 5.0, step=0.1)
    with c2:
        stock_ret= st.slider("Retorno bursátil anual", -0.50, 0.50, 0.05, step=0.01)
        credit_sp= st.slider("Spread de crédito (pp)", 0.1, 15.0, 2.0, step=0.1)
    with c3:
        housing  = st.slider("Δ% precios vivienda (interanual)", -20.0, 25.0, 5.0, step=0.5)
        m2       = st.slider("Crecimiento M2 (%)", -5.0, 25.0, 6.0, step=0.5)
    submitted = st.form_submit_button("🚨 Evaluar riesgo sistémico", use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "interest_rate": interest, "inflation": inflation, "unemployment": unemploy,
        "stock_return": stock_ret, "credit_spread": credit_sp,
        "housing_price_chg": housing, "m2_growth": m2,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])
    exp_l  = _shap.TreeExplainer(model)
    sv_f   = extract_shap_local(exp_l.shap_values(X_in))
    color  = COLORS["danger"] if prob > 0.65 else COLORS["warning"] if prob > 0.35 else COLORS["success"]
    level  = "🔴 ALERTA CRÍTICA" if prob > 0.65 else "🟡 VIGILANCIA" if prob > 0.35 else "🟢 ESTABLE"
    action = {"🟢 ESTABLE":"Monitoreo rutinario trimestral.",
              "🟡 VIGILANCIA":"Incrementar frecuencia de monitoreo; revisar exposición a crédito.",
              "🔴 ALERTA CRÍTICA":"Activar comité de riesgo; evaluar coberturas y reducir apalancamiento."}
    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""<div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:24px;text-align:center'>
          <div style='font-size:1.3rem;font-weight:800;color:{color}'>{level}</div>
          <div style='font-size:2rem;font-weight:800;color:{color};margin:8px 0'>{prob:.1%}</div>
          <div style='font-size:.8rem;color:#94a3b8'>Probabilidad de crisis sistémica</div>
        </div>""", unsafe_allow_html=True)
    with r2c:
        st.markdown(f"""<div style='background:{hex_to_rgba(color,.07)};border-left:4px solid {color};
             border-radius:8px;padding:12px;margin-top:8px;font-size:13px'>
          <strong>Acción recomendada:</strong><br>{action[level]}
        </div>""", unsafe_allow_html=True)
        st.metric("Spread crédito", f"{credit_sp:.1f}pp", "⚠️ Elevado" if credit_sp > 5 else "Normal")
    with r3:
        contrib = [(FEAT_LABELS.get(feats[i],feats[i]), float(sv_f[i])) for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        fig_l = go.Figure(go.Bar(x=[c[1] for c in contrib], y=[c[0] for c in contrib],
            orientation="h", marker_color=[COLORS["danger"] if v[1]>0 else COLORS["success"] for v in contrib]))
        fig_l.update_layout(title="Señales de riesgo sistémico (SHAP)", height=280,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#94a3b8"),
            margin=dict(t=44,b=20,l=160,r=20))
        st.plotly_chart(fig_l, use_container_width=True)

st.markdown("---")
threshold = st.slider("Umbral de alerta", 0.10, 0.80, 0.45, step=0.01)
y_true_np = np.array(y_te, dtype=int); y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)
prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)
mc1,mc2,mc3 = st.columns(3)
mc1.metric("Precisión", f"{prec:.3f}"); mc2.metric("Recall", f"{rec:.3f}", "Crítico: no perder crisis reales")
mc3.metric("F1-Score", f"{f1:.3f}")
tab1,tab2,tab3,tab4 = st.tabs(["📈 ROC","📉 Prec-Recall","🔢 Matriz","🧠 SHAP"])
with tab1: st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Alerta Temprana"), use_container_width=True)
with tab2: st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — Crisis"), use_container_width=True)
with tab3: st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Estable","Crisis"]), use_container_width=True)
with tab4: st.plotly_chart(plot_shap_bar(sv_global, feats, title="SHAP Global — Crisis", color=COLOR), use_container_width=True)
