"""
utils/helpers_macro.py — FinRisk Pro
======================================
Dominio: Macro & Regulación (Grupo C, módulos 11–14)
Cubre: Indicadores Macroeconómicos, Stress Test Multi-activo,
       Alerta Temprana de Crisis, Predicción de Quiebra (Bankruptcy)

Notas de diseño:
  - gen_economic_data(n=600): usa ciclos de diferente frecuencia por
    indicador para que el modelo generalice fuera de muestra (R² > 0).
    Esto corrige el bug de la versión anterior donde todos los ciclos
    estaban sincronizados y el test set siempre caía en fase distinta.
  - build_gdp_model(): split temporal 80/20 sin shuffle — nunca mezclar
    futuro con pasado en series de tiempo (evita look-ahead bias).
  - run_stress_test(): hereda los ASSET_CLASSES de RiskSuite (6 clases)
    que es más completo que el portafolio bancario de credit_risk_app (5 clases).
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.ensemble import GradientBoostingClassifier
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import shap

from utils.helpers_shared import SEED

np.random.seed(SEED)

# ── Constantes de dominio ─────────────────────────────────────────────────────
MACRO_LABELS = {
    "gdp_growth":    "Crecimiento PIB (%)",
    "inflation":     "Inflación (%)",
    "unemployment":  "Desempleo (%)",
    "interest_rate": "Tasa de interés (%)",
    "ism_index":     "Índice ISM",
    "consumer_conf": "Confianza del consumidor",
}

ASSET_CLASSES = ["Hipotecario", "Consumo", "Corporativo", "PYME", "Auto", "Tarjeta"]
AC_PD_SENS    = {"Hipotecario": 0.9, "Consumo": 1.5, "Corporativo": 1.1,
                 "PYME": 1.7, "Auto": 1.2, "Tarjeta": 1.8}
AC_LGD_BASE   = {"Hipotecario": 0.25, "Consumo": 0.60, "Corporativo": 0.45,
                 "PYME": 0.55, "Auto": 0.40, "Tarjeta": 0.70}

STRESS_SCENARIOS = {
    "Base (sin estrés)":            {"pd_mult": 1.0, "lgd_mult": 1.0,
                                     "rate_shock":  0.0, "color": "#16a34a"},
    "Recesión Leve (2001)":         {"pd_mult": 1.8, "lgd_mult": 1.2,
                                     "rate_shock":  0.5, "color": "#d97706"},
    "Crisis Financiera (2008)":     {"pd_mult": 3.5, "lgd_mult": 1.5,
                                     "rate_shock":  2.0, "color": "#ea580c"},
    "Crisis COVID (2020)":          {"pd_mult": 2.5, "lgd_mult": 1.3,
                                     "rate_shock": -1.0, "color": "#0ea5e9"},
    "Escenario Adverso Regulatorio":{"pd_mult": 4.0, "lgd_mult": 1.6,
                                     "rate_shock":  3.0, "color": "#dc2626"},
}


# ── Módulo 11 — Economic Indicator Prediction ─────────────────────────────────
def gen_economic_data(n: int = 600) -> pd.DataFrame:
    """
    Serie temporal sintética mensual, 1975-presente (n=600 → ~50 años).
    Ciclos de distinta frecuencia por indicador para que el modelo
    generalice fuera de muestra (bug corregido vs versión anterior).
    """
    rng   = np.random.default_rng(SEED + 20)
    t     = np.arange(n, dtype=float)
    dates = pd.date_range("1975-01-01", periods=n, freq="ME")
    trend = np.linspace(1.5, 2.8, n)

    interest  = (4.0 + np.sin(t/30*2*np.pi)*2.0 + rng.normal(0, 0.3, n)).clip(0.1, 15)
    inflation = (3.0 + np.sin(t/22*2*np.pi)*1.8 + rng.normal(0, 0.4, n)).clip(0.1, 12)
    unemploy  = (5.0 - np.sin(t/26*2*np.pi)*2.0 + rng.normal(0, 0.3, n)).clip(1.5, 15)
    ism       = (52  + np.sin(t/24*2*np.pi)*6   + rng.normal(0, 1.5, n)).clip(30, 70)
    cons_conf = (100 + np.sin(t/28*2*np.pi)*14  + rng.normal(0, 3,   n)).clip(50, 145)

    gdp = (trend
           + np.sin(t/24*2*np.pi)*1.2
           + 0.15*(ism-50)/10
           + 0.12*(cons_conf-100)/30
           - 0.12*unemploy/5
           - 0.08*inflation/4
           + rng.normal(0, 0.35, n)).clip(-5, 9)

    return pd.DataFrame({
        "date":          dates,
        "gdp_growth":    gdp.round(2),
        "inflation":     inflation.round(2),
        "unemployment":  unemploy.round(2),
        "interest_rate": interest.round(2),
        "ism_index":     ism.round(1),
        "consumer_conf": cons_conf.round(1),
    })


def build_gdp_model(df: pd.DataFrame):
    """
    XGBoost con lag de 1 mes. Split temporal 80/20 sin shuffle.
    Devuelve además df_lag (para plots de serie temporal).
    """
    feats   = ["inflation", "unemployment", "interest_rate",
               "ism_index", "consumer_conf"]
    df_lag  = df.copy()
    for f in feats:
        df_lag[f"lag_{f}"] = df_lag[f].shift(1)
    df_lag  = df_lag.dropna()
    lag_feats = [f"lag_{f}" for f in feats]

    X, y  = df_lag[lag_feats], df_lag["gdp_growth"]
    split = int(len(X) * 0.80)
    Xtr, Xte = X.iloc[:split], X.iloc[split:]
    ytr, yte  = y.iloc[:split], y.iloc[split:]

    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m = xgb.XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=8, reg_alpha=0.5, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1)
    m.fit(Xtr_s, ytr)

    yte_np = np.array(yte, dtype=float)
    yp     = m.predict(Xte_s)
    mae    = float(np.abs(yte_np - yp).mean())
    r2     = float(r2_score(yte_np, yp))

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)

    return m, sc, lag_feats, feats, df_lag, Xte, yte_np, yp, mae, r2, sv, Xte_s


# ── Módulo 12 — Stress Test Multi-activo (FUSIÓN) ────────────────────────────
# Esta versión combina:
#   - 6 clases de activo + sensibilidades individuales (de RiskSuite)
#   - Escenarios nombrados con rate_shock (de credit_risk_app)
def gen_portfolio_data(n: int = 600) -> pd.DataFrame:
    rng     = np.random.default_rng(SEED + 21)
    ac      = rng.choice(ASSET_CLASSES, n,
                          p=[0.35, 0.20, 0.18, 0.12, 0.08, 0.07])
    balance = rng.exponential(85000, n).clip(5000, 2_500_000)
    pd_base = np.array([
        float(np.clip(rng.beta(2, 10) * AC_PD_SENS[a], 0.001, 0.40))
        for a in ac])
    lgd     = np.array([
        float(np.clip(AC_LGD_BASE[a] + rng.normal(0, 0.05), 0.10, 0.95))
        for a in ac])
    ead     = balance * rng.uniform(0.85, 1.0, n)
    rating  = rng.choice(["AAA", "AA", "A", "BBB", "BB", "B"], n,
                          p=[0.05, 0.10, 0.20, 0.30, 0.25, 0.10])

    return pd.DataFrame({
        "asset_class":  ac,
        "balance":      balance.round(2),
        "pd_base":      pd_base.round(4),
        "lgd_base":     lgd.round(4),
        "ead":          ead.round(2),
        "maturity_yrs": rng.integers(1, 30, n),
        "rating":       rating,
    })


def run_stress_test(df: pd.DataFrame, scenario: str,
                    pd_override=None, lgd_override=None,
                    n_sim: int = 8000) -> dict:
    """Monte Carlo stress test con sensibilidades por clase de activo."""
    s    = STRESS_SCENARIOS.get(scenario, STRESS_SCENARIOS["Base (sin estrés)"])
    pd_m = pd_override  if pd_override  is not None else s["pd_mult"]
    lgd_m= lgd_override if lgd_override is not None else s["lgd_mult"]

    stressed = df.copy()
    for ac in ASSET_CLASSES:
        mask = stressed["asset_class"] == ac
        stressed.loc[mask, "pd_stress"]  = (
            df.loc[mask, "pd_base"] * pd_m * AC_PD_SENS[ac]).clip(0, 0.99)
        stressed.loc[mask, "lgd_stress"] = (
            df.loc[mask, "lgd_base"] * lgd_m).clip(0, 0.99)

    stressed["el_base"]   = df["pd_base"]           * df["lgd_base"]            * df["ead"]
    stressed["el_stress"] = stressed["pd_stress"]   * stressed["lgd_stress"]    * df["ead"]

    rng = np.random.default_rng(SEED)
    pd_a, lgd_a, ead_a = (stressed["pd_stress"].values,
                           stressed["lgd_stress"].values,
                           df["ead"].values)
    sim_losses = np.array([
        (rng.random(len(df)) < pd_a).astype(float) @ (lgd_a * ead_a)
        for _ in range(n_sim)
    ])
    var_95  = float(np.percentile(sim_losses, 95))
    var_99  = float(np.percentile(sim_losses, 99))
    cvar_95 = float(sim_losses[sim_losses >= var_95].mean())

    return {
        "stressed":        stressed,
        "el_base_total":   float(stressed["el_base"].sum()),
        "el_stress_total": float(stressed["el_stress"].sum()),
        "total_balance":   float(df["balance"].sum()),
        "var_95": var_95, "var_99": var_99,
        "cvar_95": cvar_95,
        "capital_req": var_99 * 1.08,
        "sim_losses": sim_losses,
    }


# ── Módulo 13 — Financial Crisis Early Warning ────────────────────────────────
def gen_crisis_data(n: int = 2000) -> pd.DataFrame:
    """Tasa de crisis ~15% via percentil 85."""
    rng      = np.random.default_rng(SEED + 22)
    interest = rng.normal(5, 1.5, n).clip(0.1, 15)
    inflation= rng.normal(3, 1.2, n).clip(0.1, 20)
    unemploy = rng.normal(5, 1.5, n).clip(1, 20)
    stock_ret= rng.normal(0.05, 0.25, n)
    credit_sp= rng.normal(2.0, 1.5, n).clip(0.1, 15)
    housing_p= rng.normal(5, 3, n)
    m2_growth= rng.normal(6, 3, n).clip(-5, 25)

    prob = (
        0.20*(interest/15) + 0.18*(inflation/20) + 0.18*(unemploy/20) +
        0.15*(credit_sp/15) - 0.12*(housing_p/10).clip(-1, 1) +
        0.10*(1 - stock_ret.clip(-1, 1)) + 0.07*(1 - m2_growth/25) +
        rng.normal(0, 0.06, n)
    ).clip(0, 1)
    thr    = float(np.percentile(prob, 85))
    crisis = (prob >= thr).astype(int)

    return pd.DataFrame({
        "interest_rate":     interest.round(2),
        "inflation":         inflation.round(2),
        "unemployment":      unemploy.round(2),
        "stock_return":      stock_ret.round(4),
        "credit_spread":     credit_sp.round(2),
        "housing_price_chg": housing_p.round(2),
        "m2_growth":         m2_growth.round(2),
        "crisis":            crisis,
    })


def build_crisis_model(df: pd.DataFrame):
    feats = ["interest_rate", "inflation", "unemployment",
             "stock_return", "credit_spread",
             "housing_price_chg", "m2_growth"]
    X, y  = df[feats], df["crisis"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           stratify=y, random_state=SEED)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
    Xr, yr = SMOTE(random_state=SEED).fit_resample(Xtr_s, ytr)

    m = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        random_state=SEED)
    m.fit(Xr, yr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, sv_g, Xte_s


# ── Módulo 14 — Bankruptcy Prediction ────────────────────────────────────────
def gen_bankruptcy_data(n: int = 3000) -> pd.DataFrame:
    """Ratios financieros. Tasa de quiebra ~15% via percentil 85."""
    rng = np.random.default_rng(SEED + 23)
    dte  = rng.normal(1.5, 0.8, n).clip(0.01, 8)
    cr   = rng.normal(1.3, 0.4, n).clip(0.1, 4)
    roa  = rng.normal(0.05, 0.04, n).clip(-0.20, 0.25)
    ic   = rng.normal(3.0, 2.0, n).clip(0.1, 15)
    npm  = rng.normal(0.08, 0.06, n).clip(-0.30, 0.40)
    ato  = rng.normal(1.2, 0.4, n).clip(0.1, 3.5)

    prob = (
        0.25*(dte/8) + 0.20*(1-cr/4).clip(0, 1) +
        0.20*(1-(roa+0.20)/.45) +
        0.20*(1-ic/15).clip(0, 1) +
        0.10*(1-(npm+0.30)/.70) +
        0.05*(1-ato/3.5) +
        rng.normal(0, 0.06, n)
    ).clip(0, 1)
    thr      = float(np.percentile(prob, 85))
    bankrupt = (prob >= thr).astype(int)

    return pd.DataFrame({
        "debt_to_equity":    dte.round(3),
        "current_ratio":     cr.round(3),
        "return_on_assets":  roa.round(4),
        "interest_coverage": ic.round(3),
        "net_profit_margin": npm.round(4),
        "asset_turnover":    ato.round(3),
        "bankrupt":          bankrupt,
    })


def build_bankruptcy_model(df: pd.DataFrame):
    feats = ["debt_to_equity", "current_ratio", "return_on_assets",
             "interest_coverage", "net_profit_margin", "asset_turnover"]
    X, y  = df[feats], df["bankrupt"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           stratify=y, random_state=SEED)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
    Xr, yr = SMOTE(random_state=SEED).fit_resample(Xtr_s, ytr)

    m = xgb.XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        use_label_encoder=False, eval_metric="logloss",
        scale_pos_weight=(yr == 0).sum() / max((yr == 1).sum(), 1),
        random_state=SEED, n_jobs=-1)
    m.fit(Xr, yr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, sv_g, Xte_s
