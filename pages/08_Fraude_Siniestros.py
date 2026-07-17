"""Módulo 08 — Fraude en Siniestros de Seguros · LightGBM + SMOTE + SHAP"""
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
from utils.helpers_insurtech import (
    gen_claims_data, build_claims_fraud_model,
    CLAIM_TYPE_MAP, LOCATION_MAP,
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["insurtech"]

@st.cache_data(show_spinner="Entrenando detector de fraude en siniestros…")
def load():
    df = gen_claims_data(5000, fraud_rate=0.08)
    return df, *build_claims_fraud_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

st.markdown("# 🔎 Detección de Fraude en Siniestros")
st.markdown("**LightGBM + SMOTE** detecta reclamaciones fraudulentas. "
            "Umbral ajustable según balance precisión/recall operativo.")
st.markdown("---")

c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC",          f"{auc:.3f}")
c2.metric("Tasa de fraude",   f"{df['is_fraud'].mean():.1%}")
c3.metric("Siniestros",       f"{len(df):,}")
c4.metric("Balanceo",         "SMOTE")

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🔎 Análisis de Reclamación</div>', unsafe_allow_html=True)

with st.form("fraud_ins_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        claim_amount   = st.number_input("Monto reclamado ($)", 100, 150000, 5000, step=500)
        claim_type     = st.selectbox("Tipo de siniestro", list(CLAIM_TYPE_MAP.keys()))
        customer_age   = st.slider("Edad del asegurado", 22, 72, 45)
    with c2:
        prev_claims    = st.slider("Reclamaciones previas", 0, 8, 0)
        location       = st.selectbox("Zona geográfica", list(LOCATION_MAP.keys()))
        days_to_report = st.slider("Días para reportar", 0, 90, 2,
                                   help="Reportes tardíos (>15 días) son señal de alerta")
    with c3:
        num_witnesses  = st.slider("Número de testigos", 0, 5, 2)
        st.markdown("""<div class="warn-box"><strong>🚩 Señales de alerta:</strong><br>
        • Monto muy superior al promedio del tipo<br>
        • Múltiples siniestros previos<br>
        • Reporte tardío (>15 días)<br>
        • Sin testigos + zona rural</div>""", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔎 Analizar reclamación",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "claim_amount": claim_amount, "claim_type_enc": CLAIM_TYPE_MAP[claim_type],
        "customer_age": customer_age, "prev_claims": prev_claims,
        "location_enc": LOCATION_MAP[location], "days_to_report": days_to_report,
        "num_witnesses": num_witnesses,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])
    exp_l  = _shap.TreeExplainer(model)
    sv_f   = extract_shap_local(exp_l.shap_values(X_in))
    color  = COLORS["danger"] if prob > 0.50 else COLORS["success"]
    flag   = "🚨 SOSPECHOSA" if prob > 0.50 else "✅ LEGÍTIMA"
    feat_labels = {
        "claim_amount": "Monto reclamado", "claim_type_enc": "Tipo siniestro",
        "customer_age": "Edad cliente", "prev_claims": "Siniestros previos",
        "location_enc": "Zona", "days_to_report": "Días para reportar",
        "num_witnesses": "Testigos",
    }
    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:28px;text-align:center'>
          <div style='font-size:1.6rem;font-weight:800;color:{color}'>{flag}</div>
          <div style='font-size:2.2rem;font-weight:800;color:{color};margin:8px 0'>{prob:.1%}</div>
          <div style='font-size:.82rem;color:#94a3b8'>Probabilidad de fraude</div>
        </div>""", unsafe_allow_html=True)
    with r2c:
        avg = df.loc[df["claim_type"] == claim_type, "claim_amount"].mean()
        st.metric("Monto vs media del tipo", f"${avg:,.0f}", f"{claim_amount/avg:.1f}x")
        fraud_rt = df.groupby("claim_type")["is_fraud"].mean().get(claim_type, 0)
        st.metric("Tasa fraude del tipo", f"{fraud_rt:.1%}")
        st.metric("Días para reportar", f"{days_to_report}d",
                  "⚠️ Tardío" if days_to_report > 15 else "✓ Normal")
    with r3:
        contrib = [(feat_labels.get(feats[i], feats[i]), float(sv_f[i]))
                   for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        fig_l = go.Figure(go.Bar(
            x=[c[1] for c in contrib], y=[c[0] for c in contrib],
            orientation="h",
            marker_color=[COLORS["danger"] if v[1] > 0 else COLORS["success"] for v in contrib]))
        fig_l.update_layout(title="Señales detectadas (SHAP)",
            height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=44,b=20,l=160,r=20))
        st.plotly_chart(fig_l, use_container_width=True)

st.markdown("---")
threshold = st.slider("Umbral de detección", 0.05, 0.80, 0.40, step=0.01)
y_true_np = np.array(y_te, dtype=int)
y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)
prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)
mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Precisión", f"{prec:.3f}")
mc2.metric("Recall",    f"{rec:.3f}")
mc3.metric("F1-Score",  f"{f1:.3f}")
mc4.metric("Alertas",   f"{y_pred_t.sum():,}")
tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC","📉 Prec-Recall","🔢 Matriz","🧠 SHAP"])
with tab1: st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Fraude Siniestros"), use_container_width=True)
with tab2: st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall"), use_container_width=True)
with tab3: st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Legítima","Fraude"]), use_container_width=True)
with tab4: st.plotly_chart(plot_shap_bar(sv_global, feats, title="SHAP Global — Fraude", color=COLOR), use_container_width=True)
