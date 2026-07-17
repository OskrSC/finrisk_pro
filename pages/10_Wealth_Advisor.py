"""Módulo 10 — Wealth Advisor · KNN + asset allocation + growth simulation"""
import streamlit as st, pandas as pd, numpy as np
import plotly.graph_objects as go
from utils.helpers_shared import (GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout)
from utils.helpers_insurtech import (gen_wealth_data, build_wealth_model,
    STRATEGY_MAP, STRATEGY_COLORS, STRATEGY_ALLOC, STRATEGY_RETURN, STRATEGY_VOL)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["insurtech"]
STRATEGY_DESC = {
    "Conservadora": "Preservación de capital. Ideal para horizontes cortos o alta aversión al riesgo.",
    "Balanceada":   "Equilibrio crecimiento-estabilidad. Adecuada para mediano-largo plazo.",
    "Agresiva":     "Maximiza crecimiento aceptando volatilidad. Requiere horizonte 10+ años.",
}

@st.cache_data(show_spinner="Entrenando recomendador KNN…")
def load():
    df = gen_wealth_data(2000)
    return df, *build_wealth_model(df)

df, model, scaler, feats, X_te, y_te, y_pred, acc = load()

st.markdown("# 💼 Wealth Advisor")
st.markdown("**KNN** que clasifica el perfil del inversionista y sugiere asignación de activos personalizada.")
st.markdown("---")
strat_counts = df["strategy_label"].value_counts()
c1,c2,c3,c4 = st.columns(4)
c1.metric("Precisión", f"{acc:.1%}"); c2.metric("Perfiles", f"{len(df):,}")
c3.metric("Estrategia común", strat_counts.idxmax()); c4.metric("Variables", str(len(feats)))

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🧑‍💼 Perfil del Inversionista</div>', unsafe_allow_html=True)
with st.form("wealth_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age    = st.slider("Edad", 22, 70, 38)
        income = st.number_input("Ingreso anual ($)", 15000, 600000, 80000, step=5000)
    with c2:
        risk_tol = st.select_slider("Tolerancia al riesgo", [1,2,3], value=2,
                                    format_func=lambda x: {1:"Baja",2:"Media",3:"Alta"}[x])
        horizon  = st.slider("Horizonte de inversión (años)", 1, 30, 10)
    with c3:
        deps    = st.slider("Dependientes económicos", 0, 5, 1)
        debt    = st.slider("Razón deuda/ingreso", 0.0, 0.60, 0.20, step=0.01)
        exp_inv = st.select_slider("Experiencia invirtiendo", [1,2,3], value=2,
                                   format_func=lambda x: {1:"Principiante",2:"Intermedio",3:"Avanzado"}[x])
    submitted = st.form_submit_button("💼 Recomendar estrategia", use_container_width=True, type="primary")

if submitted:
    X_in     = scaler.transform([[age, income, risk_tol, horizon, deps, debt, exp_inv]])
    pred_int = int(model.predict(X_in)[0])
    probas   = model.predict_proba(X_in)[0]
    strategy = STRATEGY_MAP[pred_int]
    color    = STRATEGY_COLORS[strategy]
    classes  = [STRATEGY_MAP[c] for c in model.classes_]

    r1, r2c, r3 = st.columns([1, 1, 2])
    with r1:
        st.markdown(f"""<div style='background:{hex_to_rgba(color,.10)};border:3px solid {color};
             border-radius:14px;padding:28px;text-align:center'>
          <div style='font-size:1.9rem;font-weight:900;color:{color};margin:8px 0'>{strategy}</div>
        </div>""", unsafe_allow_html=True)
        st.metric("Retorno esperado", f"{STRATEGY_RETURN[strategy]:.1%}")
        st.metric("Volatilidad", f"{STRATEGY_VOL[strategy]:.1%}")
        st.markdown(f'<div class="info-box" style="margin-top:8px">{STRATEGY_DESC[strategy]}</div>', unsafe_allow_html=True)
    with r2c:
        fig_p = go.Figure(go.Bar(x=classes, y=probas,
            marker_color=[STRATEGY_COLORS[c] for c in classes],
            text=[f"{p:.0%}" for p in probas], textposition="outside"))
        fig_p.update_layout(title="Probabilidad por estrategia",
            yaxis_range=[0,1.1], height=290,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=20,l=20,r=20))
        st.plotly_chart(fig_p, use_container_width=True)
    with r3:
        alloc = STRATEGY_ALLOC[strategy]
        fig_a = go.Figure(go.Pie(labels=list(alloc.keys()), values=list(alloc.values()),
            marker_colors=["#0ea5e9","#7c3aed","#16a34a","#94a3b8"], hole=0.42, textinfo="label+percent"))
        fig_a.update_layout(title=f"Asignación — {strategy}", height=300,
            paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=20,l=20,r=20))
        st.plotly_chart(fig_a, use_container_width=True)

    dists, indices = model.kneighbors(X_in, n_neighbors=7)
    nb_df = df.iloc[indices[0]][["age","income","risk_tolerance","horizon_years",
                                  "dependents","debt_ratio","invest_experience","strategy_label"]].copy()
    nb_df["Distancia"] = dists[0].round(3)
    with st.expander("🔍 Ver los 7 perfiles más similares (vecinos KNN)"):
        st.dataframe(nb_df.style.format({"income":"${:,.0f}","debt_ratio":"{:.1%}"}),
                     use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">📈 Simulación de Crecimiento</div>', unsafe_allow_html=True)
sim_initial = st.number_input("Inversión inicial ($)", 1000, 5000000, 100000, step=10000)
sim_years   = st.slider("Horizonte (años)", 1, 30, 15)
fig_sim = go.Figure()
years_arr = np.arange(0, sim_years + 1)
for strat in ["Conservadora","Balanceada","Agresiva"]:
    mu, sigma = STRATEGY_RETURN[strat], STRATEGY_VOL[strat]
    det = sim_initial * (1 + mu) ** years_arr
    fig_sim.add_trace(go.Scatter(x=years_arr, y=det, mode="lines", name=strat,
                                  line=dict(color=STRATEGY_COLORS[strat], width=2.5)))
    lower_base = max(1 + mu - sigma, 0.01)
    upper = sim_initial * (1 + mu + sigma) ** years_arr
    lower = sim_initial * lower_base ** years_arr
    fig_sim.add_trace(go.Scatter(
        x=np.concatenate([years_arr, years_arr[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself", fillcolor=hex_to_rgba(STRATEGY_COLORS[strat], 0.08),
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"))
fig_sim.update_layout(title=f"Proyección de ${sim_initial:,.0f} a {sim_years} años",
    xaxis_title="Año", yaxis_title="Valor ($)", legend=dict(orientation="h", y=-0.18),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=60,l=60,r=24))
st.plotly_chart(fig_sim, use_container_width=True)
final_vals = {s: sim_initial*(1+STRATEGY_RETURN[s])**sim_years for s in ["Conservadora","Balanceada","Agresiva"]}
fc1,fc2,fc3 = st.columns(3)
fc1.metric("Conservadora", f"${final_vals['Conservadora']:,.0f}")
fc2.metric("Balanceada",   f"${final_vals['Balanceada']:,.0f}", f"+{(final_vals['Balanceada']/final_vals['Conservadora']-1):.0%}")
fc3.metric("Agresiva",     f"${final_vals['Agresiva']:,.0f}",   f"+{(final_vals['Agresiva']/final_vals['Conservadora']-1):.0%}")
