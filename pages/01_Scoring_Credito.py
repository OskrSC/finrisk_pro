"""Módulo 01 — Scoring de Crédito · XGBoost + SHAP"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import shap as _shap
from sklearn.metrics import precision_score, recall_score, f1_score

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS,
    hex_to_rgba, base_layout, extract_shap_local,
    plot_roc, plot_pr, plot_conf, plot_shap_bar, plot_gauge,
    prob_to_score, risk_label, RISK_LEVEL_COLORS,
)
from utils.helpers_credit import gen_credit_data, build_credit_model

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["credito"]

@st.cache_data(show_spinner="Entrenando modelo de scoring (XGBoost)…")
def load():
    df = gen_credit_data(3000)
    return df, *build_credit_model(df)

df, model, scaler, feats, X_te, y_te, y_prob, auc, sv_global, X_te_s = load()

st.markdown("# 📊 Scoring de Crédito")
st.markdown(
    "**XGBoost + SHAP** calibrado sobre solicitudes de crédito. "
    "Predice la probabilidad de aprobación y explica cada factor."
)
st.markdown("---")

approval_rate = float(df["approved"].mean())
c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC-ROC",         f"{auc:.3f}")
c2.metric("Tasa de aprobación", f"{approval_rate:.1%}")
c3.metric("Solicitudes",     f"{len(df):,}")
c4.metric("Variables",       str(len(feats)))

# ── Sección 1: Evaluación individual ─────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">🧮 Evaluación de Solicitud Individual</div>',
            unsafe_allow_html=True)

EMP_MAP = {"Empleado": 2, "Independiente": 1, "Desempleado": 0}

with st.form("scoring_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        credit_score  = st.slider("Score crediticio (FICO)", 300, 850, 680, step=5)
        annual_income = st.number_input("Ingreso anual ($)", 12000, 250000, 65000, step=1000)
        loan_amount   = st.number_input("Monto solicitado ($)", 1000, 80000, 20000, step=500)
    with c2:
        dti_ratio     = st.slider("Razón deuda/ingreso (DTI)", 0.05, 0.60, 0.28, step=0.01)
        prev_default  = st.selectbox("Default previo", [0, 1], format_func=lambda x: "No" if x == 0 else "Sí")
        emp_years     = st.slider("Años de empleo", 0, 30, 5)
    with c3:
        num_accounts  = st.slider("Número de cuentas", 1, 15, 4)
        late_payments = st.slider("Pagos tardíos (historial)", 0, 10, 0)
        employment    = st.selectbox("Situación laboral", list(EMP_MAP.keys()))
    submitted = st.form_submit_button("📊 Calcular score", use_container_width=True, type="primary")

if submitted:
    row = pd.DataFrame([{
        "credit_score": credit_score, "annual_income": annual_income,
        "loan_amount": loan_amount, "dti_ratio": dti_ratio,
        "prev_default": prev_default, "emp_years": emp_years,
        "num_accounts": num_accounts, "late_payments": late_payments,
        "employment_enc": EMP_MAP[employment],
    }])
    X_in  = scaler.transform(row[feats])
    prob  = float(model.predict_proba(X_in)[0, 1])
    score = prob_to_score(1 - prob)          # alta prob aprobación → score alto
    label = risk_label(1 - prob)             # riesgo = inversión de aprobación

    exp_l  = _shap.TreeExplainer(model)
    sv_raw = exp_l.shap_values(X_in)
    sv_f   = extract_shap_local(sv_raw)

    decision = "✅ APROBADO" if prob > 0.5 else "❌ RECHAZADO"
    color    = COLORS["success"] if prob > 0.5 else COLORS["danger"]

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.plotly_chart(plot_gauge(score, "Credit Score", 850), use_container_width=True)
    with r2c:
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color,.08)};border:2px solid {color};
             border-radius:14px;padding:20px;text-align:center;margin-top:8px'>
          <div style='font-size:1.5rem;font-weight:800;color:{color}'>{decision}</div>
          <div style='font-size:2rem;font-weight:800;color:{color};margin:6px 0'>{prob:.1%}</div>
          <div style='font-size:.82rem;color:#94a3b8'>Prob. de aprobación</div>
        </div>""", unsafe_allow_html=True)
        st.metric("Score calculado", str(score), f"Riesgo: {label}")
        st.metric("DTI solicitado",  f"{dti_ratio:.0%}",
                  "⚠️ Alto" if dti_ratio > 0.43 else "✓ Aceptable")
    with r3:
        feat_labels = {
            "credit_score": "Score crediticio", "annual_income": "Ingreso anual",
            "loan_amount": "Monto solicitado", "dti_ratio": "DTI",
            "prev_default": "Default previo", "emp_years": "Años empleo",
            "num_accounts": "Num. cuentas", "late_payments": "Pagos tardíos",
            "employment_enc": "Situación laboral",
        }
        contrib = [(feat_labels.get(feats[i], feats[i]), float(sv_f[i]))
                   for i in range(len(feats))]
        contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        labels  = [c[0] for c in contrib]
        vals    = [c[1] for c in contrib]
        bcolors = [COLORS["success"] if v > 0 else COLORS["danger"] for v in vals]
        fig_l = go.Figure(go.Bar(
            x=vals, y=labels, orientation="h", marker_color=bcolors,
            hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
        fig_l.update_layout(
            title="Factores que impactan la aprobación (SHAP)<br>"
                  "<sup>Verde = favorece aprobación · Rojo = reduce probabilidad</sup>",
            xaxis_title="Contribución SHAP",
            height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#94a3b8"), margin=dict(t=52, b=20, l=140, r=20))
        st.plotly_chart(fig_l, use_container_width=True)

# ── Sección 2: Umbral y métricas ──────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">📐 Umbral de Decisión y Métricas</div>',
            unsafe_allow_html=True)

threshold = st.slider("Umbral de aprobación (probabilidad)", 0.20, 0.80, 0.50, step=0.01)

y_true_np  = np.array(y_te, dtype=int)
y_prob_np  = np.array(y_prob, dtype=float)
y_pred_t   = (y_prob_np >= threshold).astype(int)
prec = precision_score(y_true_np, y_pred_t, zero_division=0)
rec  = recall_score(y_true_np, y_pred_t, zero_division=0)
f1   = f1_score(y_true_np, y_pred_t, zero_division=0)
approved_n = int(y_pred_t.sum())

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Precisión", f"{prec:.3f}")
mc2.metric("Recall",    f"{rec:.3f}")
mc3.metric("F1-Score",  f"{f1:.3f}")
mc4.metric("Aprobadas", f"{approved_n:,}", f"{approved_n/len(y_pred_t):.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC", "📉 Prec-Recall", "🔢 Conf. Matrix", "🧠 SHAP Global"])
with tab1:
    st.plotly_chart(plot_roc(y_true_np, y_prob_np, "ROC — Scoring de Crédito"),
                    use_container_width=True)
with tab2:
    st.plotly_chart(plot_pr(y_true_np, y_prob_np, "Precisión-Recall — Scoring"),
                    use_container_width=True)
with tab3:
    st.plotly_chart(plot_conf(y_true_np, y_pred_t, ["Rechazado", "Aprobado"]),
                    use_container_width=True)
with tab4:
    st.plotly_chart(
        plot_shap_bar(sv_global, feats, title="Importancia SHAP Global — Scoring",
                      color=COLOR),
        use_container_width=True)

# ── Sección 3: Explorador de portafolio ──────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">🗂️ Explorador del Portafolio</div>',
            unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def score_portfolio():
    s = df.sample(min(800, len(df)), random_state=42).copy()
    Xs = scaler.transform(s[feats])
    s["prob_aprobacion"] = model.predict_proba(Xs)[:, 1]
    s["score"]   = s["prob_aprobacion"].apply(lambda p: prob_to_score(p))
    s["decision"] = (s["prob_aprobacion"] >= 0.50).map({True: "Aprobado", False: "Rechazado"})
    return s

sample = score_portfolio()

fc1, fc2, fc3 = st.columns(3)
emp_f  = fc1.multiselect("Situación laboral", df["employment_status"].unique().tolist(),
                          default=df["employment_status"].unique().tolist())
min_sc = fc2.slider("Score mínimo", 300, 850, 300, step=10)
max_dti= fc3.slider("DTI máximo", 0.05, 0.60, 0.60, step=0.01)

filt = sample[
    sample["employment_status"].isin(emp_f) &
    (sample["credit_score"] >= min_sc) &
    (sample["dti_ratio"] <= max_dti)
]

ca, cb = st.columns(2)
with ca:
    fig_dist = px.histogram(
        filt, x="score", color="decision",
        color_discrete_map={"Aprobado": COLORS["success"],
                            "Rechazado": COLORS["danger"]},
        barmode="overlay", opacity=0.7, nbins=40,
        title="Distribución de Scores por Decisión")
    fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_dist, use_container_width=True)
with cb:
    fig_sc = px.scatter(
        filt.sample(min(400, len(filt)), random_state=1),
        x="dti_ratio", y="credit_score", color="decision",
        color_discrete_map={"Aprobado": COLORS["success"],
                            "Rechazado": COLORS["danger"]},
        opacity=0.65,
        labels={"dti_ratio": "DTI", "credit_score": "Score crediticio"},
        title="Score vs DTI por Decisión")
    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_sc, use_container_width=True)

k1, k2, k3 = st.columns(3)
k1.metric("Solicitudes filtradas", f"{len(filt):,}")
k2.metric("Aprobadas",
          f"{(filt['decision']=='Aprobado').sum():,}",
          f"{(filt['decision']=='Aprobado').mean():.1%}")
k3.metric("Score promedio", f"{filt['score'].mean():.0f}")
