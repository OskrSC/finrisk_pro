"""Módulo 12 — Stress Test Multi-activo · Monte Carlo 6 clases · VaR/CVaR · Basilea III"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout,
)
from utils.helpers_macro import (
    gen_portfolio_data, run_stress_test,
    STRESS_SCENARIOS, ASSET_CLASSES,
    AC_PD_SENS, AC_LGD_BASE,
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["macro"]

@st.cache_data(show_spinner="Generando portafolio multi-activo…")
def load():
    return gen_portfolio_data(600)

df = load()

st.markdown("# 🌐 Stress Test Multi-activo")
st.markdown(
    "Monte Carlo sobre **6 clases de activo** con sensibilidades de PD/LGD individualizadas. "
    "Calcula VaR 95/99, CVaR y capital regulatorio estimado (Basilea III)."
)
st.markdown("---")

total_bal = df["balance"].sum()
base_el   = (df["pd_base"] * df["lgd_base"] * df["ead"]).sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Balance total",     f"${total_bal/1e6:.1f}M")
c2.metric("EL base",           f"${base_el/1e3:.0f}K", f"{base_el/total_bal:.2%}")
c3.metric("Préstamos",         f"{len(df):,}")
c4.metric("Clases de activo",  str(len(ASSET_CLASSES)))

# ── Composición del portafolio ────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">📊 Composición del Portafolio</div>',
            unsafe_allow_html=True)

ca, cb = st.columns(2)
with ca:
    comp = df.groupby("asset_class")["balance"].sum().reset_index()
    fig_pie = go.Figure(go.Pie(
        labels=comp["asset_class"], values=comp["balance"],
        hole=0.42, textinfo="label+percent"))
    fig_pie.update_layout(title="Exposición por Clase de Activo",
        height=350, paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=20,l=20,r=20))
    st.plotly_chart(fig_pie, use_container_width=True)
with cb:
    pd_by_class = df.groupby("asset_class")["pd_base"].mean().sort_values(ascending=False)
    palette_mc = [COLOR, "#0ea5e9", "#7c3aed", "#d97706", COLORS["danger"], COLORS["success"]]
    fig_pd = go.Figure(go.Bar(
        x=pd_by_class.index, y=pd_by_class.values,
        marker_color=palette_mc[:len(pd_by_class)],
        text=[f"{v:.1%}" for v in pd_by_class.values], textposition="outside"))
    fig_pd.update_layout(title="PD Base Promedio por Clase",
        yaxis_title="PD", yaxis_tickformat=".0%",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_pd, use_container_width=True)

# ── Configuración del escenario ───────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#0891b2">⚙️ Configuración del Escenario</div>',
            unsafe_allow_html=True)

col_cfg, col_desc = st.columns([2, 1])
with col_cfg:
    scenario = st.selectbox("Escenario de estrés", list(STRESS_SCENARIOS.keys()))
    s = STRESS_SCENARIOS[scenario]
    custom   = st.checkbox("Personalizar multiplicadores")
    if custom:
        cc1, cc2 = st.columns(2)
        pd_mult  = cc1.slider("Multiplicador PD",  1.0, 6.0, float(s["pd_mult"]),  step=0.1)
        lgd_mult = cc2.slider("Multiplicador LGD", 1.0, 2.5, float(s["lgd_mult"]), step=0.05)
    else:
        pd_mult, lgd_mult = s["pd_mult"], s["lgd_mult"]
    n_sim = st.select_slider("Simulaciones Monte Carlo",
                              [500, 2000, 5000, 8000, 15000], value=8000)
with col_desc:
    color = s["color"]
    st.markdown(f"""
    <div style='background:{hex_to_rgba(color,.10)};border:2px solid {color};
         border-radius:12px;padding:16px;margin-top:28px'>
      <div style='font-size:1rem;font-weight:700;color:{color}'>{scenario}</div>
      <div style='margin-top:10px;font-size:13px'>
        <b>PD ×{pd_mult:.1f}</b> · <b>LGD ×{lgd_mult:.1f}</b><br>
        <span style='color:#94a3b8;font-size:12px'>Rate shock: {s['rate_shock']:+.1f}pp</span>
      </div>
    </div>""", unsafe_allow_html=True)

# ── Resultados ────────────────────────────────────────────────────────────────
res      = run_stress_test(df, scenario, pd_override=pd_mult,
                           lgd_override=lgd_mult, n_sim=n_sim)
stressed = res["stressed"]

mc1,mc2,mc3,mc4,mc5 = st.columns(5)
mc1.metric("EL Base",          f"${res['el_base_total']/1e3:.0f}K")
mc2.metric("EL Estresada",     f"${res['el_stress_total']/1e3:.0f}K",
           delta_color="inverse")
mc3.metric("VaR 99% (MC)",     f"${res['var_99']/1e3:.0f}K")
mc4.metric("CVaR 95%",         f"${res['cvar_95']/1e3:.0f}K", "Pérdida media en cola")
mc5.metric("Capital req. BIII",f"${res['capital_req']/1e3:.0f}K")

tab1, tab2, tab3, tab4 = st.tabs(["📊 EL por Clase","📉 Distribución MC","🔥 Mapa de Calor","📋 Detalle"])
with tab1:
    by_cls = stressed.groupby("asset_class").agg(
        el_base=("el_base","sum"), el_stress=("el_stress","sum")).reset_index()
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(name="EL Base", x=by_cls["asset_class"],
        y=by_cls["el_base"], marker_color=COLORS["success"], opacity=0.85))
    fig_bar.add_trace(go.Bar(name="EL Estresada", x=by_cls["asset_class"],
        y=by_cls["el_stress"], marker_color=color, opacity=0.85))
    fig_bar.update_layout(barmode="group", title="EL Base vs Estresada — 6 Clases",
        xaxis_title="Clase de Activo", yaxis_title="EL ($)",
        legend=dict(orientation="h", y=-0.18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=60,l=60,r=20))
    st.plotly_chart(fig_bar, use_container_width=True)
with tab2:
    fig_mc = go.Figure(go.Histogram(
        x=res["sim_losses"]/1e3, nbinsx=80,
        marker_color=COLOR, opacity=0.75))
    fig_mc.add_vline(x=res["el_stress_total"]/1e3, line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text=f"EL ${res['el_stress_total']/1e3:.0f}K")
    fig_mc.add_vline(x=res["var_95"]/1e3, line_dash="dot",
        line_color=COLORS["warning"],
        annotation_text=f"VaR95 ${res['var_95']/1e3:.0f}K")
    fig_mc.add_vline(x=res["var_99"]/1e3, line_dash="solid",
        line_color=COLORS["danger"],
        annotation_text=f"VaR99 ${res['var_99']/1e3:.0f}K")
    fig_mc.update_layout(
        title=f"Distribución Monte Carlo ({n_sim:,} simulaciones) — {scenario}",
        xaxis_title="Pérdida ($K)", yaxis_title="Frecuencia",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44,b=44,l=60,r=20))
    st.plotly_chart(fig_mc, use_container_width=True)
with tab3:
    pd_grid  = np.linspace(0.01, 0.40, 15)
    lgd_grid = np.linspace(0.10, 0.90, 15)
    avg_ead  = df["ead"].mean()
    z_grid   = np.array([[pv*lv*avg_ead*len(df)/1e3 for pv in pd_grid]
                          for lv in lgd_grid])
    fig_hm = go.Figure(go.Heatmap(
        x=pd_grid, y=lgd_grid, z=z_grid,
        colorscale="RdYlGn_r", colorbar=dict(title="EL ($K)")))
    avg_pd  = stressed["pd_stress"].mean()
    avg_lgd = stressed["lgd_stress"].mean()
    fig_hm.add_trace(go.Scatter(
        x=[avg_pd], y=[avg_lgd], mode="markers+text",
        marker=dict(color="white", size=14, symbol="star",
                    line=dict(color="black", width=2)),
        text=[scenario[:14]], textposition="top right"))
    fig_hm.update_layout(title="Mapa de Calor EL — PD × LGD",
        xaxis_title="PD promedio", yaxis_title="LGD promedio",
        xaxis_tickformat=".0%", yaxis_tickformat=".0%",
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=60,l=70,r=20))
    st.plotly_chart(fig_hm, use_container_width=True)
with tab4:
    detail = stressed.groupby("asset_class").agg(
        balance=("balance","mean"), pd_base=("pd_base","mean"),
        pd_stress=("pd_stress","mean"), lgd_base=("lgd_base","mean"),
        lgd_stress=("lgd_stress","mean"),
        el_base=("el_base","sum"), el_stress=("el_stress","sum")).reset_index()
    detail.columns = ["Clase","Balance","PD Base","PD Stress","LGD Base",
                       "LGD Stress","EL Base","EL Stress"]
    st.dataframe(
        detail.style.format({
            "Balance":"${:,.0f}","PD Base":"{:.2%}","PD Stress":"{:.2%}",
            "LGD Base":"{:.2%}","LGD Stress":"{:.2%}",
            "EL Base":"${:,.0f}","EL Stress":"${:,.0f}",
        }).bar(subset=["PD Stress","EL Stress"], color=["#86efac","#fca5a5"]),
        use_container_width=True, hide_index=True)

    st.markdown("**Comparativa de todos los escenarios:**")
    comp_rows = []
    for sname in STRESS_SCENARIOS:
        r = run_stress_test(df, sname, n_sim=300)
        comp_rows.append({
            "Escenario": sname,
            "EL Estresada": r["el_stress_total"],
            "EL / Balance":  r["el_stress_total"] / r["total_balance"],
            "VaR 99%":       r["var_99"],
            "CVaR 95%":      r["cvar_95"],
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df.style.format({
        "EL Estresada":"${:,.0f}", "EL / Balance":"{:.2%}",
        "VaR 99%":"${:,.0f}", "CVaR 95%":"${:,.0f}",
    }).bar(subset=["EL / Balance"], color=["#86efac","#fca5a5"]),
        use_container_width=True, hide_index=True)
