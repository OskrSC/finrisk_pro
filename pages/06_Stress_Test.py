"""Módulo 06 — Stress Test (FUSIÓN) · Bancario + Multi-activo · Monte Carlo"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.helpers_shared import (
    GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout,
)
from utils.helpers_credit import (
    gen_loan_portfolio, run_bank_stress, STRESS_SCENARIOS_BANK,
)
from utils.helpers_macro import (
    gen_portfolio_data, run_stress_test,
    STRESS_SCENARIOS, ASSET_CLASSES,
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

@st.cache_data(show_spinner="Generando portafolios para stress test…")
def load():
    df_bank = gen_loan_portfolio(500)
    df_mc   = gen_portfolio_data(600)
    return df_bank, df_mc

df_bank, df_mc = load()

st.markdown("# ⚡ Stress Test de Portafolios")
st.markdown(
    "Dos vistas complementarias: **Portafolio Bancario** (shocks uniformes sobre PD/LGD "
    "con escenarios históricos) y **Portafolio Multi-activo** (sensibilidades diferenciadas "
    "por clase de activo, Monte Carlo con VaR/CVaR y capital Basilea III)."
)
st.markdown("---")

tab_bank, tab_mc = st.tabs([
    "🏦 Portafolio Bancario",
    "🌐 Portafolio Multi-activo (6 clases)",
])

# ══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1 — PORTAFOLIO BANCARIO
# ══════════════════════════════════════════════════════════════════════════════
with tab_bank:
    st.markdown('<div class="section-title">⚙️ Configuración del Escenario Bancario</div>',
                unsafe_allow_html=True)

    cb1, cb2 = st.columns([2, 1])
    with cb1:
        scenario_b = st.selectbox("Escenario", list(STRESS_SCENARIOS_BANK.keys()),
                                  key="scen_bank")
        custom_b   = st.checkbox("Personalizar multiplicadores", key="cust_bank")
        s_b = STRESS_SCENARIOS_BANK[scenario_b]
        if custom_b:
            bcc1, bcc2 = st.columns(2)
            pd_b  = bcc1.slider("Multiplicador PD",  1.0, 6.0, float(s_b["pd_mult"]),  step=0.1, key="pd_b")
            lgd_b = bcc2.slider("Multiplicador LGD", 1.0, 2.5, float(s_b["lgd_mult"]), step=0.05, key="lgd_b")
        else:
            pd_b, lgd_b = s_b["pd_mult"], s_b["lgd_mult"]
        n_sim_b = st.select_slider("Simulaciones MC", [500, 2000, 5000, 8000],
                                   value=5000, key="sim_b")
    with cb2:
        color_b = s_b["color"]
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color_b,.10)};border:2px solid {color_b};
             border-radius:12px;padding:16px;margin-top:24px'>
          <div style='font-size:1rem;font-weight:700;color:{color_b}'>{scenario_b}</div>
          <div style='margin-top:8px;font-size:13px'>
            <b>PD ×{pd_b:.1f}</b> · <b>LGD ×{lgd_b:.1f}</b>
          </div>
        </div>""", unsafe_allow_html=True)

    res_b = run_bank_stress(df_bank, scenario_b,
                             pd_override=pd_b, lgd_override=lgd_b,
                             n_sim=n_sim_b)
    stressed_b = res_b["stressed"]

    mc1,mc2,mc3,mc4,mc5 = st.columns(5)
    mc1.metric("Balance total",       f"${res_b['total_balance']/1e6:.1f}M")
    mc2.metric("EL Base",             f"${res_b['el_base_total']/1e3:.0f}K")
    mc3.metric("EL Estresada",        f"${res_b['el_stress_total']/1e3:.0f}K",
               delta_color="inverse")
    mc4.metric("VaR 99% (MC)",        f"${res_b['var_99']/1e3:.0f}K")
    mc5.metric("Capital requerido",   f"${res_b['capital_req']/1e3:.0f}K")

    bb1, bb2 = st.columns(2)
    with bb1:
        by_class_b = stressed_b.groupby("asset_class").agg(
            el_base=("el_base","sum"), el_stress=("el_stress","sum")).reset_index()
        fig_bar_b = go.Figure()
        fig_bar_b.add_trace(go.Bar(name="EL Base", x=by_class_b["asset_class"],
                                    y=by_class_b["el_base"], marker_color=COLORS["success"]))
        fig_bar_b.add_trace(go.Bar(name="EL Estresada", x=by_class_b["asset_class"],
                                    y=by_class_b["el_stress"], marker_color=color_b))
        fig_bar_b.update_layout(barmode="group", title="EL Base vs Estresada por Clase",
            xaxis_title="Clase de Activo", yaxis_title="EL ($)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44,b=44,l=60,r=20),
            legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig_bar_b, use_container_width=True)
    with bb2:
        fig_mc_b = go.Figure(go.Histogram(
            x=res_b["sim_losses"]/1e3, nbinsx=60,
            marker_color=GROUP_COLORS["credito"], opacity=0.75))
        fig_mc_b.add_vline(x=res_b["el_stress_total"]/1e3,
                            line_dash="dash", line_color=COLORS["warning"],
                            annotation_text=f"EL ${res_b['el_stress_total']/1e3:.0f}K")
        fig_mc_b.add_vline(x=res_b["var_99"]/1e3,
                            line_dash="solid", line_color=COLORS["danger"],
                            annotation_text=f"VaR99 ${res_b['var_99']/1e3:.0f}K")
        fig_mc_b.update_layout(
            title=f"Distribución MC ({n_sim_b:,} simulaciones)",
            xaxis_title="Pérdida ($K)", yaxis_title="Frecuencia",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44,b=44,l=60,r=20))
        st.plotly_chart(fig_mc_b, use_container_width=True)

    with st.expander("📊 Comparativa de todos los escenarios bancarios"):
        comp_rows = []
        for sname, s_data in STRESS_SCENARIOS_BANK.items():
            r = run_bank_stress(df_bank, sname, n_sim=300)
            comp_rows.append({
                "Escenario": sname,
                "EL Estresada": r["el_stress_total"],
                "EL / Balance":  r["el_stress_total"] / r["total_balance"],
                "VaR 99%":       r["var_99"],
                "Capital req.":  r["capital_req"],
            })
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df.style.format({
            "EL Estresada": "${:,.0f}", "EL / Balance": "{:.2%}",
            "VaR 99%": "${:,.0f}", "Capital req.": "${:,.0f}",
        }).bar(subset=["EL / Balance"], color=["#86efac","#fca5a5"]),
            use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2 — MULTI-ACTIVO
# ══════════════════════════════════════════════════════════════════════════════
with tab_mc:
    st.markdown('<div class="section-title">⚙️ Configuración del Escenario Multi-activo</div>',
                unsafe_allow_html=True)

    cm1, cm2 = st.columns([2, 1])
    with cm1:
        scenario_m = st.selectbox("Escenario", list(STRESS_SCENARIOS.keys()),
                                  key="scen_mc")
        custom_m   = st.checkbox("Personalizar multiplicadores", key="cust_mc")
        s_m = STRESS_SCENARIOS[scenario_m]
        if custom_m:
            mcc1, mcc2 = st.columns(2)
            pd_m  = mcc1.slider("Multiplicador PD",  1.0, 6.0, float(s_m["pd_mult"]),  step=0.1, key="pd_m")
            lgd_m = mcc2.slider("Multiplicador LGD", 1.0, 2.5, float(s_m["lgd_mult"]), step=0.05, key="lgd_m")
        else:
            pd_m, lgd_m = s_m["pd_mult"], s_m["lgd_mult"]
        n_sim_m = st.select_slider("Simulaciones MC", [500, 2000, 5000, 8000],
                                   value=5000, key="sim_m")
    with cm2:
        color_m = s_m["color"]
        st.markdown(f"""
        <div style='background:{hex_to_rgba(color_m,.10)};border:2px solid {color_m};
             border-radius:12px;padding:16px;margin-top:24px'>
          <div style='font-size:1rem;font-weight:700;color:{color_m}'>{scenario_m}</div>
          <div style='margin-top:8px;font-size:13px'>
            <b>PD ×{pd_m:.1f}</b> · <b>LGD ×{lgd_m:.1f}</b><br>
            <span style='color:#94a3b8;font-size:12px'>
              Rate shock: {s_m['rate_shock']:+.1f}pp
            </span>
          </div>
        </div>""", unsafe_allow_html=True)

    res_m = run_stress_test(df_mc, scenario_m,
                             pd_override=pd_m, lgd_override=lgd_m,
                             n_sim=n_sim_m)
    stressed_m = res_m["stressed"]

    mm1,mm2,mm3,mm4,mm5 = st.columns(5)
    mm1.metric("Balance total",    f"${res_m['total_balance']/1e6:.1f}M")
    mm2.metric("EL Base",          f"${res_m['el_base_total']/1e3:.0f}K")
    mm3.metric("EL Estresada",     f"${res_m['el_stress_total']/1e3:.0f}K",
               delta_color="inverse")
    mm4.metric("CVaR 95%",         f"${res_m['cvar_95']/1e3:.0f}K", "Pérdida media en cola")
    mm5.metric("Capital req. BIII",f"${res_m['capital_req']/1e3:.0f}K")

    mb1, mb2 = st.columns(2)
    with mb1:
        by_class_m = stressed_m.groupby("asset_class").agg(
            el_base=("el_base","sum"),
            el_stress=("el_stress","sum")).reset_index()
        fig_bar_m = go.Figure()
        fig_bar_m.add_trace(go.Bar(name="EL Base", x=by_class_m["asset_class"],
                                    y=by_class_m["el_base"], marker_color=COLORS["success"]))
        fig_bar_m.add_trace(go.Bar(name="EL Estresada", x=by_class_m["asset_class"],
                                    y=by_class_m["el_stress"], marker_color=color_m))
        fig_bar_m.update_layout(barmode="group", title="EL por Clase de Activo (6 clases)",
            xaxis_title="Clase", yaxis_title="EL ($)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44,b=44,l=60,r=20),
            legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig_bar_m, use_container_width=True)
    with mb2:
        # Mapa de calor PD × LGD
        pd_grid  = np.linspace(0.01, 0.40, 12)
        lgd_grid = np.linspace(0.10, 0.90, 12)
        avg_ead  = df_mc["ead"].mean()
        z_grid   = np.array([[pv*lv*avg_ead*len(df_mc)/1e3
                               for pv in pd_grid] for lv in lgd_grid])
        fig_hm = go.Figure(go.Heatmap(
            x=pd_grid, y=lgd_grid, z=z_grid,
            colorscale="RdYlGn_r",
            colorbar=dict(title="EL ($K)")))
        avg_pd  = stressed_m["pd_stress"].mean()
        avg_lgd = stressed_m["lgd_stress"].mean()
        fig_hm.add_trace(go.Scatter(
            x=[avg_pd], y=[avg_lgd], mode="markers+text",
            marker=dict(color="white", size=14, symbol="star",
                        line=dict(color="black", width=2)),
            text=[scenario_m[:12]], textposition="top right"))
        fig_hm.update_layout(
            title="Mapa de Calor: EL (PD × LGD)",
            xaxis_title="PD promedio",
            yaxis_title="LGD promedio",
            xaxis_tickformat=".0%", yaxis_tickformat=".0%",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=44, b=60, l=70, r=20))
        st.plotly_chart(fig_hm, use_container_width=True)

    # Distribución MC + comparativa de escenarios
    fig_mc_m = go.Figure(go.Histogram(
        x=res_m["sim_losses"]/1e3, nbinsx=60,
        marker_color=GROUP_COLORS["macro"], opacity=0.75))
    fig_mc_m.add_vline(x=res_m["el_stress_total"]/1e3,
                        line_dash="dash", line_color=COLORS["warning"],
                        annotation_text=f"EL ${res_m['el_stress_total']/1e3:.0f}K")
    fig_mc_m.add_vline(x=res_m["var_99"]/1e3,
                        line_dash="solid", line_color=COLORS["danger"],
                        annotation_text=f"VaR99 ${res_m['var_99']/1e3:.0f}K")
    fig_mc_m.update_layout(
        title=f"Distribución Monte Carlo — {scenario_m} ({n_sim_m:,} sims)",
        xaxis_title="Pérdida total ($K)", yaxis_title="Frecuencia",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=44, b=44, l=60, r=20))
    st.plotly_chart(fig_mc_m, use_container_width=True)

    with st.expander("📊 Comparativa de todos los escenarios multi-activo"):
        rows_m = []
        for sname in STRESS_SCENARIOS:
            r = run_stress_test(df_mc, sname, n_sim=300)
            rows_m.append({
                "Escenario": sname,
                "EL Estresada": r["el_stress_total"],
                "EL / Balance":  r["el_stress_total"] / r["total_balance"],
                "VaR 95%":       r["var_95"],
                "VaR 99%":       r["var_99"],
                "CVaR 95%":      r["cvar_95"],
            })
        comp_m = pd.DataFrame(rows_m)
        st.dataframe(comp_m.style.format({
            "EL Estresada": "${:,.0f}", "EL / Balance": "{:.2%}",
            "VaR 95%": "${:,.0f}", "VaR 99%": "${:,.0f}",
            "CVaR 95%": "${:,.0f}",
        }).bar(subset=["EL / Balance"], color=["#86efac","#fca5a5"]),
            use_container_width=True, hide_index=True)
