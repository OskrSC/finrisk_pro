"""Módulo 03 — Fraude Transaccional · RandomForest + SMOTE + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import shap as _shap
from sklearn.metrics import precision_score, recall_score, f1_score

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout,
    extract_shap_local, plot_roc, plot_pr, plot_conf, plot_shap_bar,
)
from utils.helpers_credit import gen_fraud_txn_data, build_fraud_txn_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["credito"]

@st.cache_data(show_spinner="Entrenando detector de fraude transaccional…")
def load():
    df = gen_fraud_txn_data(5000, fraud_rate=0.04)
    return df, *build_fraud_txn_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, ap, sv_global, X_te_s = load()

st.markdown("# 🔍 Detección de Fraude Transaccional")
st.markdown(
    "**RandomForest + SMOTE + SHAP** para detectar transacciones fraudulentas "
    "en tiempo real con análisis de señales de comportamiento."
)
st.markdown("---")

fraud_rate = float(df["is_fraud"].mean())
c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC",           f"{auc:.3f}")
c2.metric("Average Precision", f"{ap:.3f}")
c3.metric("Tasa de fraude",    f"{fraud_rate:.1%}", "Dataset sintético")
c4.metric("Transacciones",     f"{len(df):,}")

MERCHANT_CATS = {0: "Alimentación", 1: "Transporte", 2: "Electrónica",
                 3: "Entretenimiento", 4: "Internacional"}

# ── Sección 1: Evaluación de transacción ─────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">💳 Análisis de Transacción en Tiempo Real</div>',
            unsafe_allow_html=True)

with st.form("fraud_txn_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        amount       = st.number_input("Monto de la transacción ($)", 1.0, 9999.0, 250.0, step=10.0)
        hour         = st.slider("Hora del día (0-23)", 0, 23, 14)
        distance_km  = st.number_input("Distancia al comercio habitual (km)", 0.0, 5000.0, 8.0, step=1.0)
    with c2:
        freq_day     = st.slider("Transacciones en el día", 1, 25, 3)
        merchant_cat = st.selectbox("Categoría del comercio",
                                    list(MERCHANT_CATS.keys()),
                                    format_func=lambda x: MERCHANT_CATS[x])
    with c3:
        is_online    = st.selectbox("Canal", [0, 1],
                                    format_func=lambda x: "Presencial" if x == 0 else "En línea")
        st.markdown("""<div class="warn-box"><strong>🚩 Señales de alerta:</strong><br>
        • Montos atípicos (muy altos o "redondos")<br>
        • Transacciones nocturnas (1-5 AM)<br>
        • Distancia >200 km del comercio habitual<br>
        • Alta frecuencia en el mismo día<br>
        • Comercio internacional + canal en línea</div>""", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔍 Analizar transacción",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "amount": amount, "hour": hour, "distance_km": distance_km,
        "freq_day": freq_day, "merchant_cat": merchant_cat, "is_online": is_online,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = extract_shap_local(sv_raw)

    color    = COLORS["danger"] if prob > 0.50 else COLORS["success"]
    decision = "🚨 SOSPECHOSA" if prob > 0.50 else "✅ LEGÍTIMA"

    feat_labels = {
        "amount": "Monto", "hour": "Hora del día",
        "distance_km": "Distancia", "freq_day": "Freq. en el día",
        "merchant_cat": "Categoría comercio", "is_online": "Canal en línea",
    }
    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:28px;text-align:center'>
          <div style='font-size:1.6rem;font-weight:800;color:{color}'>{decision}</div>
          <div style='font-size:2.2rem;font-weight:800;color:{color};margin:8px 0'>{prob:.1%}</div>
          <div style='font-size:.82rem;color:#94a3b8'>Probabilidad de fraude</div>
        </div>""", unsafe_allow_html=True)
    with r2c:
        avg_fraud_amount = df.loc[df["is_fraud"]==1, "amount"].mean()
        st.metric("Monto vs fraude típico", f"${avg_fraud_amount:,.0f}",
                  f"{amount/avg_fraud_amount:.1f}x" if avg_fraud_amount > 0 else "N/A")
        st.metric("Distancia a comercio", f"{distance_km:.0f} km",
                  "⚠️ Inusual" if distance_km > 200 else "✓ Normal")
        st.metric("Canal", "En línea" if is_online else "Presencial",
                  "⚠️ Mayor riesgo" if is_online else "✓ Presencial")
    with r3:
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
            title="Señales detectadas en la transacción (SHAP)",
            xaxis_title="Contribución al riesgo",
            height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=44, b=20, l=130, r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Sección 2: Rendimiento y dashboard ───────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📐 Umbral y Rendimiento</div>', unsafe_allow_html=True)

threshold = st.slider("Umbral de detección de fraude", 0.05, 0.80, 0.40, step=0.01)
y_true_np = np.array(y_te, dtype=int)
y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)

prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Precisión", f"{prec:.3f}")
mc2.metric("Recall",    f"{rec:.3f}", "↑ recall = menos fraudes sin detectar")
mc3.metric("F1-Score",  f"{f1:.3f}")
mc4.metric("Alertas",   f"{y_pred_t.sum():,}", f"{y_pred_t.mean():.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC", "📉 Prec-Recall", "🔢 Matriz", "🧠 SHAP"])
with tab1:
    st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Fraude Transaccional"),
                    use_container_width=True)
with tab2:
    st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — Fraude"),
                    use_container_width=True)
with tab3:
    st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Legítima", "Fraude"]),
                    use_container_width=True)
with tab4:
    st.plotly_chart(plot_shap_bar(sv_global, feats,
                                  title="SHAP Global — Fraude Transaccional",
                                  color=COLOR), use_container_width=True)

st.markdown("---")
st.markdown('<div class="section-title">📊 Dashboard de Transacciones</div>',
            unsafe_allow_html=True)
ca, cb = st.columns(2)
with ca:
    fig_box = go.Figure()
    for label, mask, color in [("Legítima", df["is_fraud"]==0, COLORS["success"]),
                                ("Fraude",   df["is_fraud"]==1, COLORS["danger"])]:
        fig_box.add_trace(go.Histogram(
            x=df.loc[mask, "amount"], name=label,
            opacity=0.65, nbinsx=40, marker_color=color))
    fig_box.update_layout(barmode="overlay",
        title="Distribución de Montos: Legítima vs Fraude",
        xaxis_title="Monto ($)", yaxis_title="Frecuencia",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_box, use_container_width=True)
with cb:
    heat = df.groupby(["hour", "is_fraud"]).size().reset_index(name="n")
    fraud_h = heat[heat["is_fraud"]==1].set_index("hour")["n"]
    fig_h = go.Figure(go.Bar(
        x=fraud_h.index, y=fraud_h.values,
        marker_color=COLORS["danger"], opacity=0.8))
    fig_h.update_layout(
        title="Distribución Horaria de Fraudes",
        xaxis_title="Hora del día", yaxis_title="Número de fraudes",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_h, use_container_width=True)
