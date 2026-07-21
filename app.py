import streamlit as st

st.set_page_config(
    page_title="FinRisk Pro",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Grupo A: Crédito y Riesgo Bancario ───────────────────────────────────────
pg_scoring   = st.Page("pages/01_Scoring_Credito.py",       title="Scoring de Crédito",          icon="📊", url_path="scoring")
pg_default   = st.Page("pages/02_Default_Prediction.py",    title="Predicción de Default",        icon="⚠️",  url_path="default")
pg_fraud_txn = st.Page("pages/03_Fraude_Transaccional.py",  title="Fraude Transaccional",         icon="🔍", url_path="fraude-txn")
pg_aml       = st.Page("pages/04_AML_Lavado_Dinero.py",     title="AML — Lavado de Dinero",      icon="🚔", url_path="aml")
pg_rating    = st.Page("pages/05_Rating_Corporativo.py",    title="Rating Corporativo",           icon="🏢", url_path="rating")
pg_stress_b  = st.Page("pages/06_Stress_Test.py",           title="Stress Test",                  icon="⚡", url_path="stress")

# ── Grupo B: InsurTech ────────────────────────────────────────────────────────
pg_pricing   = st.Page("pages/07_Pricing_Polizas.py",       title="Pricing de Pólizas",          icon="💰", url_path="pricing")
pg_fraud_ins = st.Page("pages/08_Fraude_Siniestros.py",     title="Fraude en Siniestros",        icon="🔎", url_path="fraude-sin")
pg_seg_ins   = st.Page("pages/09_Segmentacion_Asegurados.py", title="Segmentación Asegurados",   icon="🎯", url_path="seg-aseg")
pg_wealth    = st.Page("pages/10_Wealth_Advisor.py",        title="Wealth Advisor",               icon="💼", url_path="wealth")

# ── Grupo C: Macro & Regulación ──────────────────────────────────────────────
pg_gdp       = st.Page("pages/11_Indicadores_Macro.py",     title="Indicadores Macro",            icon="📈", url_path="macro")
pg_stress_mc = st.Page("pages/12_Stress_Test_Macro.py",     title="Stress Test Multi-activo",     icon="🌐", url_path="stress-mc")
pg_ews       = st.Page("pages/13_Alerta_Temprana.py",       title="Alerta Temprana de Crisis",    icon="🚨", url_path="alerta")
pg_bankrupt  = st.Page("pages/14_Quiebra_Corporativa.py",   title="Predicción de Quiebra",       icon="📉", url_path="quiebra")

# ── Inicio ─────────────────────────────────────────────────────────────────────
pg_home = st.Page("home.py", title="Inicio", icon="🏠", default=True)

pg = st.navigation({
    "FinRisk Pro":              [pg_home],
    "Crédito y Riesgo Bancario":[pg_scoring, pg_default, pg_fraud_txn,
                                  pg_aml, pg_rating, pg_stress_b],
    "InsurTech — Seguros":      [pg_pricing, pg_fraud_ins, pg_seg_ins, pg_wealth],
    "Macro & Regulación":       [pg_gdp, pg_stress_mc, pg_ews, pg_bankrupt],
})

from utils.helpers_shared import GLOBAL_CSS
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

pg.run()
