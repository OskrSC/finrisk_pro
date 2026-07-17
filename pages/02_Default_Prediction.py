"""Módulo 02 — Predicción de Default · LightGBM + SMOTE + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import shap as _shap
from sklearn.metrics import precision_score, recall_score, f1_score

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS,
    hex_to_rgba, base_layout, extract_shap_local,
    plot_roc, plot_pr, plot_conf, plot_shap_bar, plot_gauge,
    prob_to_score, risk_label, RISK_LEVEL_COLORS,
)
from utils.helpers_credit import gen_default_data, build_default_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["credito"]

@st.cache_data(show_spinner="Entrenando modelo de default (LightGBM + SMOTE)…")
def load():
    df = gen_default_data(4000)
    return df, *build_default_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

st.markdown("# ⚠️ Predicción de Default de Préstamos")
st.markdown(
    "**LightGBM + SMOTE** para estimar la probabilidad de impago a 12 meses. "
    "Umbral de decisión ajustable con métricas en vivo."
)
st.markdown("---")

default_rate = float(df["default"].mean())
c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC",      f"{auc:.3f}")
c2.metric("Tasa de default", f"{default_rate:.1%}", "Dataset sintético")
c3.metric("Préstamos",    f"{len(df):,}")
c4.metric("Balanceo",     "SMOTE", "~20% default → balanceado")

# ── Sección 1: Evaluación individual ─────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">🔎 Evaluación de Préstamo Individual</div>',
            unsafe_allow_html=True)

with st.form("default_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        credit_score  = st.slider("Score crediticio", 300, 850, 650, step=5)
        annual_income = st.number_input("Ingreso anual ($)", 10000, 300000, 55000, step=1000)
        loan_amount   = st.number_input("Monto del préstamo ($)", 500, 100000, 25000, step=500)
    with c2:
        dti_ratio     = st.slider("Razón deuda/ingreso (DTI)", 0.05, 0.65, 0.32, step=0.01)
        prev_default  = st.selectbox("Default previo", [0, 1],
                                     format_func=lambda x: "No" if x == 0 else "Sí")
        loan_term     = st.selectbox("Plazo (meses)", [12, 24, 36, 48, 60], index=2)
    with c3:
        interest_rate = st.slider("Tasa de interés (%)", 5.0, 28.0, 15.0, step=0.5)
        months_open   = st.slider("Meses de historial crediticio", 1, 120, 36)
        revolving_util= st.slider("Utilización de crédito revolvente", 0.0, 1.0, 0.30, step=0.01)
    submitted = st.form_submit_button("⚠️ Evaluar riesgo de default",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "credit_score": credit_score, "annual_income": annual_income,
        "loan_amount": loan_amount, "dti_ratio": dti_ratio,
        "prev_default": prev_default, "loan_term": loan_term,
        "interest_rate": interest_rate, "months_open": months_open,
        "revolving_util": revolving_util,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])
    score = prob_to_score(prob)
    label = risk_label(prob)
    color = RISK_LEVEL_COLORS.get(label, COLORS["neutral"])

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = extract_shap_local(sv_raw)

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.plotly_chart(plot_gauge(prob * 100, "Prob. Default (%)"), use_container_width=True)
    with r2c:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:2px solid {color};
             border-radius:14px;padding:20px;text-align:center;margin-top:8px'>
          <div style='font-size:2rem;font-weight:800;color:{color}'>{prob:.1%}</div>
          <div style='font-size:.9rem;color:{color};font-weight:600'>Prob. de Default</div>
          <div style='font-size:.82rem;color:#94a3b8;margin-top:4px'>Riesgo: {label}</div>
        </div>""", unsafe_allow_html=True)

        monthly_payment = (loan_amount * (interest_rate/100/12) /
                           (1 - (1 + interest_rate/100/12)**(-loan_term)))
        st.metric("Pago mensual estimado", f"${monthly_payment:,.0f}")
        st.metric("Total a pagar", f"${monthly_payment*loan_term:,.0f}")

    with r3:
        feat_labels = {
            "credit_score": "Score crediticio", "annual_income": "Ingreso anual",
            "loan_amount": "Monto préstamo", "dti_ratio": "DTI",
            "prev_default": "Default previo", "loan_term": "Plazo (meses)",
            "interest_rate": "Tasa interés", "months_open": "Historial (meses)",
            "revolving_util": "Utilización revolving",
        }
        contrib = [(feat_labels.get(feats[i], feats[i]), float(sv_f[i]))
                   for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        labels  = [c[0] for c in contrib]
        vals    = [c[1] for c in contrib]
        bcolors = [COLORS["danger"] if v > 0 else COLORS["success"] for v in vals]
        fig_l = go.Figure(go.Bar(
            x=vals, y=labels, orientation="h", marker_color=bcolors,
            hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
        fig_l.update_layout(
            title="Drivers del riesgo de default (SHAP)",
            xaxis_title="Contribución SHAP",
            height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=44, b=20, l=160, r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Sección 2: Umbral y métricas operativas ──────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📐 Umbral de Decisión y Métricas Operativas</div>',
            unsafe_allow_html=True)
st.markdown('<div class="warn-box">⚠️ Un falso negativo (no detectar un default) genera pérdida crediticia directa. Ajusta el umbral según el apetito de riesgo de la institución.</div>',
            unsafe_allow_html=True)

threshold = st.slider("Umbral de clasificación (prob. default)", 0.10, 0.80, 0.40, step=0.01)
y_true_np = np.array(y_te, dtype=int)
y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)

prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)
flagged = int(y_pred_t.sum())
avg_loan = df["loan_amount"].mean()
capital_at_risk = flagged * avg_loan * 0.45

mc1, mc2, mc3, mc4, mc5 = st.columns(5)
mc1.metric("Precisión",       f"{prec:.3f}")
mc2.metric("Recall",          f"{rec:.3f}")
mc3.metric("F1-Score",        f"{f1:.3f}")
mc4.metric("Alertas generadas", f"{flagged:,}", f"{flagged/len(y_pred_t):.1%}")
mc5.metric("Capital en riesgo (proxy)", f"${capital_at_risk/1e3:.0f}K")

tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC", "📉 Prec-Recall", "🔢 Matriz", "🧠 SHAP"])
with tab1:
    st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Predicción de Default"),
                    use_container_width=True)
with tab2:
    st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — Default"),
                    use_container_width=True)
with tab3:
    st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["No Default", "Default"]),
                    use_container_width=True)
with tab4:
    st.plotly_chart(plot_shap_bar(sv_global, feats,
                                  title="Importancia SHAP Global — Default",
                                  color=COLOR), use_container_width=True)
    st.markdown('<div class="info-box">El DTI y el score crediticio suelen dominar el riesgo de impago. "Revolving util" alto (>70%) es una señal de sobreendeudamiento activo.</div>',
                unsafe_allow_html=True)
