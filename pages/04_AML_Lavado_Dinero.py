"""Módulo 04 — AML Anti-Money Laundering · XGBoost + SHAP"""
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
from utils.helpers_credit import gen_aml_data, build_aml_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["credito"]

@st.cache_data(show_spinner="Entrenando modelo AML (XGBoost)…")
def load():
    df = gen_aml_data(3000)
    return df, *build_aml_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

st.markdown("# 🚔 AML — Detección de Lavado de Dinero")
st.markdown(
    "**XGBoost** con indicadores de comportamiento transaccional para identificar "
    "operaciones sospechosas según patrones típicos de lavado de dinero (structuring, "
    "smurfing, mule accounts)."
)
st.markdown("---")

susp_rate = float(df["is_suspicious"].mean())
c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC",               f"{auc:.3f}")
c2.metric("Tasa de sospechosas",   f"{susp_rate:.1%}")
c3.metric("Transacciones",         f"{len(df):,}")
c4.metric("Indicadores AML",       str(len(feats)))

# ── Sección 1: Evaluación individual ─────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">🔎 Análisis de Operación AML</div>',
            unsafe_allow_html=True)

with st.form("aml_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        amount       = st.number_input("Monto de la transacción ($)",
                                       10.0, 500000.0, 3500.0, step=100.0)
        freq         = st.slider("Frecuencia semanal", 1, 20, 3)
        is_intl      = st.selectbox("¿Transacción internacional?", [0, 1],
                                    format_func=lambda x: "No" if x == 0 else "Sí")
    with c2:
        prev_susp    = st.selectbox("¿Reportes previos de sospecha?", [0, 1],
                                    format_func=lambda x: "No" if x == 0 else "Sí")
        cust_age     = st.slider("Edad del cliente", 18, 80, 42)
        account_age  = st.slider("Antigüedad de cuenta (meses)", 1, 240, 36)
    with c3:
        st.markdown("""
        <div class="info-box" style="margin-top:8px">
        <strong>🔑 Patrones de lavado típicos:</strong><br>
        <b>Structuring:</b> montos justo bajo $10,000<br>
        <b>Smurfing:</b> múltiples transacciones pequeñas<br>
        <b>Mule accounts:</b> cuentas nuevas con alta frecuencia<br>
        <b>Layering:</b> transferencias internacionales frecuentes
        </div>""", unsafe_allow_html=True)
        structuring = 1 if (amount % 10000) < 500 else 0
        st.info(f"🚩 Structuring detectado: {'**SÍ**' if structuring else 'No'} "
                f"(monto {'cercano a' if structuring else 'alejado de'} múltiplos de $10,000)")
    submitted = st.form_submit_button("🚔 Evaluar operación AML",
                                      use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "transaction_amount": amount, "frequency_per_week": freq,
        "is_international": is_intl, "prev_suspicious": prev_susp,
        "customer_age": cust_age, "account_age_months": account_age,
        "structuring_flag": structuring,
    }])
    X_in = scaler.transform(row[feats])
    prob = float(model.predict_proba(X_in)[0, 1])

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = extract_shap_local(sv_raw)

    color    = (COLORS["danger"]  if prob > 0.65 else
                COLORS["warning"] if prob > 0.35 else COLORS["success"])
    decision = ("🚨 ALTA SOSPECHA" if prob > 0.65 else
                "🟡 VIGILANCIA"    if prob > 0.35 else "✅ NORMAL")
    sar_rec  = ("Generar SAR inmediato" if prob > 0.65 else
                "Monitoreo intensificado 30 días" if prob > 0.35 else
                "Seguimiento rutinario")

    feat_labels = {
        "transaction_amount":  "Monto transacción",
        "frequency_per_week":  "Frecuencia semanal",
        "is_international":    "Internacional",
        "prev_suspicious":     "Reportes previos",
        "customer_age":        "Edad cliente",
        "account_age_months":  "Antigüedad cuenta",
        "structuring_flag":    "Flag structuring",
    }

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:24px;text-align:center'>
          <div style='font-size:1.4rem;font-weight:800;color:{color}'>{decision}</div>
          <div style='font-size:2rem;font-weight:800;color:{color};margin:8px 0'>{prob:.1%}</div>
          <div style='font-size:.82rem;color:#94a3b8'>Prob. de sospecha AML</div>
        </div>""", unsafe_allow_html=True)
    with r2c:
        st.markdown(f"""
        <div class="{'danger-box' if prob > 0.65 else 'warn-box' if prob > 0.35 else 'info-box'}"
             style="margin-top:8px">
          <strong>Acción recomendada:</strong><br>{sar_rec}
        </div>""", unsafe_allow_html=True)
        st.metric("Structuring flag", "⚠️ SÍ" if structuring else "✓ No")
        st.metric("Internacionalidad", "⚠️ Sí" if is_intl else "✓ Doméstica")
        st.metric("Frecuencia semanal", f"{freq}x",
                  "⚠️ Alta" if freq > 8 else "Normal")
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
            title="Indicadores de sospecha AML (SHAP)",
            xaxis_title="Contribución al riesgo",
            height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=44, b=20, l=160, r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Sección 2: Umbral y métricas ──────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📐 Umbral de Detección y Métricas</div>',
            unsafe_allow_html=True)

threshold = st.slider("Umbral de alerta AML", 0.10, 0.80, 0.40, step=0.01)
y_true_np = np.array(y_te, dtype=int)
y_prob_np = np.array(y_prob, dtype=float)
y_pred_t  = (y_prob_np >= threshold).astype(int)

prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Precisión",      f"{prec:.3f}")
mc2.metric("Recall",         f"{rec:.3f}", "Crítico: no perder lavado real")
mc3.metric("F1-Score",       f"{f1:.3f}")
mc4.metric("SARs potenciales", f"{y_pred_t.sum():,}", f"{y_pred_t.mean():.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC", "📉 Prec-Recall", "🔢 Matriz", "🧠 SHAP"])
with tab1:
    st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Detección AML"),
                    use_container_width=True)
with tab2:
    st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — AML"),
                    use_container_width=True)
with tab3:
    st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Normal", "Sospechosa"]),
                    use_container_width=True)
with tab4:
    st.plotly_chart(plot_shap_bar(sv_global, feats,
                                  title="SHAP Global — AML", color=COLOR),
                    use_container_width=True)

# ── Sección 3: Dashboard AML ─────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📊 Dashboard de Riesgo AML</div>',
            unsafe_allow_html=True)

ca, cb = st.columns(2)
with ca:
    fig_amt = go.Figure()
    for label, mask, color in [
        ("Normal",     df["is_suspicious"]==0, COLORS["success"]),
        ("Sospechosa", df["is_suspicious"]==1, COLORS["danger"]),
    ]:
        fig_amt.add_trace(go.Box(
            y=df.loc[mask, "transaction_amount"], name=label,
            marker_color=color, boxmean=True))
    fig_amt.update_layout(
        title="Distribución de Montos: Normal vs Sospechosa",
        yaxis_title="Monto ($)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_amt, use_container_width=True)
with cb:
    struct_rate = df.groupby("structuring_flag")["is_suspicious"].mean()
    fig_s = go.Figure(go.Bar(
        x=["Sin structuring", "Con structuring"],
        y=struct_rate.values,
        marker_color=[COLORS["success"], COLORS["danger"]],
        text=[f"{v:.1%}" for v in struct_rate.values],
        textposition="outside"))
    fig_s.update_layout(
        title="Tasa de Sospecha con/sin Structuring",
        yaxis_title="Tasa de sospecha", yaxis_tickformat=".0%",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_s, use_container_width=True)
