import streamlit as st

st.set_page_config(
    page_title="FinRisk Pro",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.helpers_shared import GLOBAL_CSS, GROUP_COLORS, hex_to_rgba
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

st.markdown("# 🏦 FinRisk Pro")
st.markdown(
    "**Plataforma integral de riesgo financiero** — 14 módulos de ML explicables "
    "en tres grupos: Crédito, InsurTech y Macro & Regulación."
)
st.markdown("---")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Módulos activos",  "14", "3 grupos temáticos")
c2.metric("Modelos ML/NLP",  "11", "XGBoost · LightGBM · KNN")
c3.metric("Técnicas",        "SHAP + SMOTE", "Explicabilidad + Balanceo")
c4.metric("Stack",           "Open Source",  "100% gratuito")

st.markdown("---")

MODULES = {
    "💳 Crédito y Riesgo Bancario": {
        "color": GROUP_COLORS["credito"],
        "items": [
            ("📊", "Scoring de Crédito",        "XGBoost + SHAP · perfil de aprobación y drivers de riesgo"),
            ("⚠️",  "Predicción de Default",     "LightGBM + SMOTE + SHAP · PD a 12 meses con umbral ajustable"),
            ("🔍", "Fraude Transaccional",       "RandomForest + SMOTE + SHAP · detección en tiempo real"),
            ("🚔", "AML — Lavado de Dinero",    "XGBoost · reglas de structuring + patrones de comportamiento"),
            ("🏢", "Rating Corporativo",         "XGBoost multiclase + radar financiero · AAA → BBB"),
            ("⚡", "Stress Test Bancario",       "Monte Carlo · VaR/CVaR · capital regulatorio Basilea III"),
        ],
    },
    "🛡️ InsurTech — Seguros": {
        "color": GROUP_COLORS["insurtech"],
        "items": [
            ("💰", "Pricing de Pólizas",         "XGBoost Regressor + SHAP · cotizador actuarial por perfil"),
            ("🔎", "Fraude en Siniestros",       "LightGBM + SMOTE + SHAP · señales de reclamaciones anómalas"),
            ("🎯", "Segmentación de Asegurados", "K-Means + Elbow · segmentos accionables con estrategias"),
            ("💼", "Wealth Advisor",              "KNN + perfil de riesgo · asignación de activos personalizada"),
        ],
    },
    "🌐 Macro & Regulación": {
        "color": GROUP_COLORS["macro"],
        "items": [
            ("📈", "Indicadores Macroeconómicos","XGBoost con lag temporal · proyección de PIB sin look-ahead bias"),
            ("🌐", "Stress Test Multi-activo",   "Monte Carlo 6 clases · sensibilidades PD/LGD por tipo de activo"),
            ("🚨", "Alerta Temprana de Crisis",  "GradientBoosting + SMOTE · 7 indicadores sistémicos"),
            ("📉", "Predicción de Quiebra",      "XGBoost + SMOTE + SHAP · ratios de solvencia y cobertura"),
        ],
    },
}

for group_name, group_data in MODULES.items():
    color = group_data["color"]
    st.markdown(
        f"<div style='font-size:1rem;font-weight:700;color:{color};"
        f"margin:1.4rem 0 .8rem;padding-left:12px;"
        f"border-left:4px solid {color}'>{group_name}</div>",
        unsafe_allow_html=True,
    )
    items = group_data["items"]
    for row_start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (icon, name, desc) in zip(cols, items[row_start:row_start+3]):
            with col:
                st.markdown(f"""
                <div style='border:1px solid #e2e8f0;border-radius:12px;
                     padding:14px 16px;margin-bottom:8px;height:90px'>
                  <div style='display:flex;align-items:center;gap:8px;margin-bottom:4px'>
                    <span style='font-size:1.1rem'>{icon}</span>
                    <span style='font-size:13px;font-weight:700;color:#e2e8f0'>{name}</span>
                  </div>
                  <p style='font-size:11.5px;color:#64748b;margin:0'>{desc}</p>
                </div>""", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<div class="info-box">💡 <strong>Datos sintéticos</strong> con semillas fijas '
    '(reproducibles). En producción: conectar con CBS bancario, CRM o APIs de mercado. '
    'Todas las cifras son ilustrativas.</div>',
    unsafe_allow_html=True,
)
