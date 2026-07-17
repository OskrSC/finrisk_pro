# 🏦 FinRisk Pro

**Plataforma integral de riesgo financiero** — 14 módulos de Machine Learning explicables,
organizados en tres grupos temáticos: Crédito y Riesgo Bancario, InsurTech y Macro & Regulación.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Open Source](https://img.shields.io/badge/Stack-100%25%20Open%20Source-brightgreen)](https://github.com)

---

## 📋 Tabla de contenidos

- [Descripción](#descripción)
- [Módulos](#módulos)
- [Arquitectura](#arquitectura)
- [Stack tecnológico](#stack-tecnológico)
- [Instalación local](#instalación-local)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Datos](#datos)
- [Notas técnicas](#notas-técnicas)
- [Licencia](#licencia)

---

## Descripción

FinRisk Pro es una aplicación web de analítica de riesgo construida con **Streamlit** y un stack
de ML 100% open source. Integra modelos de clasificación, regresión y clustering con
explicabilidad **SHAP** en una interfaz profesional de tema oscuro, diseñada para analistas
de riesgo, actuarios y equipos de regulación financiera.

**Características principales:**

- 🤖 **11 modelos de ML** entrenados sobre datos sintéticos reproducibles (semilla fija)
- 🔍 **Explicabilidad SHAP** local y global en todos los modelos supervisados
- ⚖️ **SMOTE** para manejo de clases desbalanceadas (fraude, crisis, quiebra)
- 📊 **Visualizaciones interactivas** con Plotly — curvas ROC, SHAP bars, Monte Carlo
- 🎯 **Umbral de decisión ajustable** con métricas operativas en tiempo real
- 🌐 **Tema oscuro** optimizado — fondos transparentes, texto legible en todos los gráficos

---

## Módulos

### 💳 Grupo A — Crédito y Riesgo Bancario

| # | Módulo | Modelo | Técnica | Métrica |
|---|--------|--------|---------|---------|
| 01 | Scoring de Crédito | XGBoost | Clasificación binaria + SHAP | AUC > 0.95 |
| 02 | Predicción de Default | LightGBM | SMOTE + SHAP | AUC > 0.90 |
| 03 | Fraude Transaccional | RandomForest | SMOTE + SHAP | AUC > 0.98 |
| 04 | AML — Lavado de Dinero | XGBoost | Scale pos weight + SHAP | AUC > 0.85 |
| 05 | Rating Corporativo | XGBoost | Multiclase (AAA→BBB) + radar | Acc > 0.99 |
| 06 | Stress Test Bancario | Monte Carlo | VaR 95/99 · CVaR · Basilea III | 8,000 sims |

### 🛡️ Grupo B — InsurTech / Seguros

| # | Módulo | Modelo | Técnica | Métrica |
|---|--------|--------|---------|---------|
| 07 | Pricing de Pólizas | XGBoost Regressor | SHAP actuarial | R² > 0.95 |
| 08 | Fraude en Siniestros | LightGBM | SMOTE + SHAP | AUC > 0.98 |
| 09 | Segmentación de Asegurados | K-Means | Elbow method | 4 segmentos |
| 10 | Wealth Advisor | KNN | Perfil de riesgo + asset allocation | Acc > 0.84 |

### 🌐 Grupo C — Macro & Regulación

| # | Módulo | Modelo | Técnica | Métrica |
|---|--------|--------|---------|---------|
| 11 | Indicadores Macroeconómicos | XGBoost | Lag temporal, sin look-ahead bias | R² > 0 |
| 12 | Stress Test Multi-activo | Monte Carlo | 6 clases · PD/LGD sensibilidades | 8,000 sims |
| 13 | Alerta Temprana de Crisis | GradientBoosting | SMOTE + 7 indicadores sistémicos | AUC > 0.84 |
| 14 | Predicción de Quiebra | XGBoost | SMOTE + ratios Altman-like | AUC > 0.83 |

---

## Arquitectura

```
finrisk_pro/
│
├── app.py                      ← Entry point: st.navigation() con 14 módulos
├── home.py                     ← Dashboard ejecutivo de inicio
├── requirements.txt
├── .streamlit/
│   └── config.toml             ← Tema oscuro profesional
│
├── utils/
│   ├── helpers_shared.py       ← Capa compartida: paleta, SHAP, plots, CSS
│   ├── helpers_credit.py       ← Generadores y modelos — Grupo A (6 módulos)
│   ├── helpers_insurtech.py    ← Generadores y modelos — Grupo B (4 módulos)
│   └── helpers_macro.py        ← Generadores y modelos — Grupo C (4 módulos)
│
└── pages/
    ├── 01_Scoring_Credito.py
    ├── 02_Default_Prediction.py
    ├── 03_Fraude_Transaccional.py
    ├── 04_AML_Lavado_Dinero.py
    ├── 05_Rating_Corporativo.py
    ├── 06_Stress_Test.py
    ├── 07_Pricing_Polizas.py
    ├── 08_Fraude_Siniestros.py
    ├── 09_Segmentacion_Asegurados.py
    ├── 10_Wealth_Advisor.py
    ├── 11_Indicadores_Macro.py
    ├── 12_Stress_Test_Macro.py
    ├── 13_Alerta_Temprana.py
    └── 14_Quiebra_Corporativa.py
```

**Principio de diseño de la capa compartida:**
- `helpers_shared.py` es la única fuente de verdad para colores, plots y SHAP
- Ningún helper de dominio reimplementa funciones de `helpers_shared`
- Cada página importa de su dominio + shared — sin imports cruzados entre dominios

---

## Stack tecnológico

| Categoría | Librería | Versión | Uso |
|-----------|----------|---------|-----|
| Frontend | Streamlit | 1.35.0 | UI, navegación, widgets |
| Visualización | Plotly | 5.22.0 | Gráficas interactivas |
| ML — Gradient Boosting | XGBoost | 2.0.3 | Clasificación y regresión |
| ML — Gradient Boosting | LightGBM | 4.5.0 | Clasificación con SMOTE |
| ML — Ensemble | scikit-learn | 1.5.0 | RandomForest, KMeans, KNN, GBM |
| Balanceo de clases | imbalanced-learn | 0.12.3 | SMOTE para clases minoritarias |
| Explicabilidad | SHAP | 0.45.1 | Importancia local y global |
| Datos | pandas / numpy | 2.2.2 / 1.26.4 | Manipulación de datos |
| Estadística | scipy / statsmodels | 1.13.1 / 0.14.2 | Distribuciones y tests |

---

## Instalación local

### Requisitos previos
- Python 3.11 o superior
- pip o conda

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/TU_USUARIO/finrisk-pro.git
cd finrisk-pro

# 2. Crear entorno virtual (recomendado)
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
streamlit run app.py
```

La aplicación estará disponible en `http://localhost:8501`

---

## Estructura del proyecto

### Capa compartida (`utils/helpers_shared.py`)

Contiene las utilidades reutilizadas por los 14 módulos:

| Función | Descripción |
|---------|-------------|
| `base_layout()` | Layout base Plotly con tema oscuro transparente |
| `hex_to_rgba()` | Conversión segura de colores (evita bug Plotly 8-digit hex) |
| `extract_shap_local()` | Extracción SHAP robusta — maneja tensores 2D/3D/list |
| `plot_roc()` | Curva ROC con AUC |
| `plot_pr()` | Curva Precisión-Recall con Average Precision |
| `plot_conf()` | Matriz de confusión como heatmap |
| `plot_shap_bar()` | Importancia SHAP global (barras horizontales) |
| `plot_shap_local()` | Contribuciones SHAP individuales (rojo/verde) |
| `plot_gauge()` | Indicador de aguja para scores y probabilidades |
| `prob_to_score()` | Probabilidad → score tipo FICO (300–850) |
| `risk_label()` | Probabilidad → etiqueta 5 niveles (Muy Bajo → Muy Alto) |

### Convenciones de código

- **Semillas separadas por dominio:** credit `SEED+0..+5`, insurtech `SEED+10..+13`, macro `SEED+20..+23`
- **Tipos numpy-safe:** todos los modelos devuelven `yte`/`yp` como `np.ndarray` (evita `ValueError` de sklearn con pandas Series de índice no contiguo)
- **Sin `expanded=`** en `st.navigation()` — incompatible con Streamlit < 1.37
- **`set_page_config()`** solo en `app.py`, como primera instrucción

---

## Datos

Todos los datasets son **sintéticos** generados con semillas fijas (reproducibles).
No contienen datos personales reales ni información de ninguna institución financiera.

| Módulo | n muestras | Tasa de evento | Generador |
|--------|------------|----------------|-----------|
| Scoring crédito | 3,000 | 52% aprobación | `gen_credit_data()` |
| Default | 4,000 | 20% default | `gen_default_data()` |
| Fraude transaccional | 5,000 | 4% fraude | `gen_fraud_txn_data()` |
| AML | 3,000 | 8% sospechoso | `gen_aml_data()` |
| Rating corporativo | 2,500 | 4 clases balanceadas | `gen_corporate_data()` |
| Portafolio bancario | 500 préstamos | — | `gen_loan_portfolio()` |
| Pricing seguros | 4,000 | — (regresión) | `gen_insurance_data()` |
| Fraude siniestros | 5,000 | 8% fraude | `gen_claims_data()` |
| Segmentación asegurados | 3,000 | 4 segmentos | `gen_insur_segment_data()` |
| Wealth advisor | 2,000 | 3 estrategias | `gen_wealth_data()` |
| Indicadores macro | 600 meses (1975–2024) | — (regresión) | `gen_economic_data()` |
| Portafolio multi-activo | 600 créditos | — | `gen_portfolio_data()` |
| Alerta temprana crisis | 2,500 | 15% crisis | `gen_crisis_data()` |
| Predicción quiebra | 3,000 | 15% quiebra | `gen_bankruptcy_data()` |

**En producción:** reemplazar los generadores sintéticos con conectores al CBS bancario,
CRM, APIs de mercado o bases de datos históricas regulatorias.

---

## Notas técnicas

### Modelo de PIB (Módulo 11)
Usa **split temporal 80/20 sin shuffle** — el 20% de test siempre corresponde al período más reciente, evitando look-ahead bias. El R² puede ser bajo (predicción macroeconómica a 1 mes es inherentemente difícil) pero el modelo supera consistentemente un baseline ingenuo.

### Stress Test Monte Carlo (Módulos 06 y 12)
Cada simulación genera pérdidas estocásticas por préstamo usando `rng.random() < PD_estresada`. Con 8,000 simulaciones la distribución converge estable. El **capital requerido** se estima como `VaR_99 × 1.06` (aproximación Basilea III simplificada).

### SMOTE y desbalance de clases
Los módulos de fraude (4–8% positivos), AML (8%), crisis (15%) y quiebra (15%) aplican **SMOTE** solo sobre el conjunto de entrenamiento — nunca sobre test, para evitar optimismo en las métricas.

---

## Estadísticas del proyecto

- 📁 **20 archivos Python**
- 📝 **~3,970 líneas de código**
- 🧩 **14 módulos funcionales**
- 🤖 **11 modelos ML** (5 XGBoost, 2 LightGBM, 1 RandomForest, 1 GBM, 1 KNN, 1 KMeans)
- 📊 **2 motores de simulación** Monte Carlo independientes

---

## Licencia

Este proyecto está bajo la **Licencia MIT**. Ver el archivo [LICENSE](LICENSE) para más detalles.

---

*Desarrollado como proyecto de portafolio de Data Science Financiero.*
*Todos los datos son sintéticos con fines ilustrativos y educativos.*
