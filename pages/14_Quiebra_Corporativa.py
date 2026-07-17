"""Módulo 14 — Predicción de Quiebra Corporativa · XGBoost + SMOTE + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import shap as _shap
from sklearn.metrics import precision_score, recall_score, f1_score
from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba,
    extract_shap_local, plot_roc, plot_pr, plot_conf, plot_shap_bar,
)
from utils.helpers_macro import gen_bankruptcy_data, build_bankruptcy_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["macro"]

@st.cache_data(show_spinner="Entrenando modelo de predicción de quiebra…")
def load():
    df = gen_bankruptcy_data(3000)
    return df, *build_bankruptcy_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

FEAT_LABELS = {
    "debt_to_equity":"Deuda/Patrimonio (D/E)","current_ratio":"Razón corriente",
    "return_on_assets":"ROA","interest_coverage":"Cobertura intereses",
    "net_profit_margin":"Margen neto","asset_turnover":"Rotación activos",
}

st.markdown("# 📉 Predicción de Quiebra Corporativa")
st.markdown("**XGBoost + SMOTE** estima la probabilidad de insolvencia a 12 meses usando ratios financieros.")
st.markdown("---")
c1,c2,c3,c4 = st.columns(4)
c1.metric("AUC-ROC", f"{auc:.3f}"); c2.metric("Tasa de quiebra", f"{df['bankrupt'].mean():.1%}")
c3.metric("Empresas", f"{len(df):,}"); c4.metric("Ratios financieros", str(len(feats)))

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">🏢 Evaluación Financiera</div>', unsafe_allow_html=True)

with st.form("bankrupt_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        dte = st.slider("Deuda/Patrimonio (D/E)", 0.0, 8.0, 1.2, step=0.05)
        cr  = st.slider("Razón corriente", 0.1, 4.0, 1.3, step=0.05)
    with c2:
        roa = st.slider("ROA", -0.20, 0.25, 0.05, step=0.005, format="%.3f")
        ic  = st.slider("Cobertura de intereses", 0.1, 15.0, 3.0, step=0.1)
    with c3:
        npm = st.slider("Margen neto", -0.30, 0.40, 0.08, step=0.005, format="%.3f")
        ato = st.slider("Rotación de activos", 0.1, 3.5, 1.2, step=0.05)
    submitted = st.form_submit_button("📉 Evaluar riesgo de quiebra", use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "debt_to_equity":dte, "current_ratio":cr, "return_on_assets":roa,
        "interest_coverage":ic, "net_profit_margin":npm, "asset_turnover":ato,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])
    exp_l = _shap.TreeExplainer(model)
    sv_f  = extract_shap_local(exp_l.shap_values(X_in))
    color  = COLORS["danger"] if prob > 0.60 else COLORS["warning"] if prob > 0.30 else COLORS["success"]
    level  = "Alto Riesgo" if prob > 0.60 else "Riesgo Moderado" if prob > 0.30 else "Saludable"
    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""<div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:24px;text-align:center'>
          <div style='font-size:.8rem;color:#94a3b8;font-weight:600'>PROBABILIDAD DE QUIEBRA</div>
          <div style='font-size:2rem;font-weight:800;color:{color};margin:8px 0'>{prob:.1%}</div>
          <div style='font-size:.95rem;font-weight:600;color:{color}'>{level}</div>
        </div>""", unsafe_allow_html=True)
    with r2c:
        z_approx = 1.2*(1/(1+dte)) + 3.3*roa + 1.0*ato + 0.6*cr
        st.metric("Z-Score aproximado", f"{z_approx:.2f}", "Análogo a Altman Z")
        st.metric("Cobertura intereses", f"{ic:.1f}x", "Saludable" if ic > 3 else "⚠️ Riesgo")
        st.metric("ROA", f"{roa:.2%}", "✓ Positivo" if roa > 0 else "⚠️ Negativo")
    with r3:
        contrib = [(FEAT_LABELS.get(feats[i],feats[i]), float(sv_f[i])) for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        fig_l = go.Figure(go.Bar(x=[c[1] for c in contrib], y=[c[0] for c in contrib],
            orientation="h", marker_color=[COLORS["danger"] if v[1]>0 else COLORS["success"] for v in contrib]))
        fig_l.update_layout(title="Drivers del riesgo de quiebra (SHAP)", height=280,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#94a3b8"),
            margin=dict(t=44,b=20,l=170,r=20))
        st.plotly_chart(fig_l, use_container_width=True)

st.markdown("---")
threshold = st.slider("Umbral de clasificación", 0.10, 0.80, 0.40, step=0.01)
y_true_np = np.array(y_te, dtype=int); y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)
prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)
mc1,mc2,mc3 = st.columns(3)
mc1.metric("Precisión",f"{prec:.3f}"); mc2.metric("Recall",f"{rec:.3f}"); mc3.metric("F1",f"{f1:.3f}")
tab1,tab2,tab3,tab4 = st.tabs(["📈 ROC","📉 Prec-Recall","🔢 Matriz","🧠 SHAP"])
with tab1: st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Quiebra"), use_container_width=True)
with tab2: st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — Quiebra"), use_container_width=True)
with tab3: st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Solvente","Quiebra"]), use_container_width=True)
with tab4: st.plotly_chart(plot_shap_bar(sv_global, feats, title="SHAP Global — Quiebra", color=COLOR), use_container_width=True)

st.markdown("---")
sample = df.sample(min(600,len(df)), random_state=42)
fig_sc = px.scatter(sample, x="debt_to_equity", y="return_on_assets",
    color="bankrupt", color_continuous_scale=["#16a34a","#dc2626"], opacity=0.65,
    labels={"debt_to_equity":"D/E","return_on_assets":"ROA","bankrupt":"Quiebra"},
    title="D/E vs ROA — Separación de Riesgo de Quiebra")
fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=44,l=60,r=20))
st.plotly_chart(fig_sc, use_container_width=True)
