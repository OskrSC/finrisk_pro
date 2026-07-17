"""
utils/helpers_credit.py — FinRisk Pro
=======================================
Dominio: Crédito y Riesgo Bancario (Grupo A, módulos 01–06)
Cubre: Scoring, Default, Fraude Transaccional, AML, Rating, Stress Test

Imports de funciones compartidas (plots, colores, SHAP) vienen
exclusivamente de helpers_shared — ninguna utilidad duplicada aquí.
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import shap

from utils.helpers_shared import SEED, extract_shap_local

np.random.seed(SEED)

# ── Módulo 01 — Credit Scoring ────────────────────────────────────────────────
def gen_credit_data(n: int = 3000) -> pd.DataFrame:
    """Dataset sintético de solicitudes de crédito. Tasa de aprobación ~52%."""
    rng = np.random.default_rng(SEED)
    credit_score   = rng.integers(300, 850, n)
    annual_income  = rng.normal(55000, 18000, n).clip(12000, 250000)
    loan_amount    = rng.normal(22000, 8000, n).clip(1000, 80000)
    dti            = rng.uniform(0.05, 0.60, n)
    prev_default   = rng.choice([0, 1], n, p=[0.82, 0.18])
    emp_years      = rng.integers(0, 30, n)
    num_accounts   = rng.integers(1, 15, n)
    late_payments  = rng.integers(0, 10, n)
    employment     = rng.choice(["Employed", "Self-employed", "Unemployed"],
                                 n, p=[0.70, 0.20, 0.10])
    emp_enc = {"Employed": 2, "Self-employed": 1, "Unemployed": 0}

    score_norm  = (credit_score - 300) / 550
    prob_approve = (
        0.40 * score_norm +
        0.20 * (1 - dti) +
        0.15 * (annual_income - 12000) / 238000 +
        0.10 * (1 - prev_default) +
        0.10 * (emp_years / 30) +
        0.05 * (1 - late_payments / 10) +
        rng.normal(0, 0.05, n)
    ).clip(0, 1)
    approved = (prob_approve > 0.48).astype(int)

    return pd.DataFrame({
        "credit_score":      credit_score,
        "annual_income":     annual_income.astype(int),
        "loan_amount":       loan_amount.astype(int),
        "dti_ratio":         dti.round(3),
        "prev_default":      prev_default,
        "emp_years":         emp_years,
        "num_accounts":      num_accounts,
        "late_payments":     late_payments,
        "employment_status": employment,
        "employment_enc":    [emp_enc[e] for e in employment],
        "approved":          approved,
    })


def build_credit_model(df: pd.DataFrame):
    feats = ["credit_score", "annual_income", "loan_amount", "dti_ratio",
             "prev_default", "emp_years", "num_accounts", "late_payments",
             "employment_enc"]
    X, y = df[feats], df["approved"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=SEED, n_jobs=-1)
    m.fit(Xtr_s, ytr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, sv_g, Xte_s


# ── Módulo 02 — Loan Default Prediction ──────────────────────────────────────
def gen_default_data(n: int = 4000) -> pd.DataFrame:
    """Dataset de préstamos bancarios. Tasa de default ~20% (percentil 80)."""
    rng = np.random.default_rng(SEED + 1)
    credit_score   = rng.integers(300, 850, n)
    income         = rng.normal(58000, 20000, n).clip(10000, 300000)
    loan_amount    = rng.normal(25000, 9000, n).clip(500, 100000)
    dti            = rng.uniform(0.05, 0.65, n)
    prev_default   = rng.choice([0, 1], n, p=[0.80, 0.20])
    loan_term      = rng.choice([12, 24, 36, 48, 60], n)
    interest_rate  = rng.uniform(5, 28, n).round(2)
    months_open    = rng.integers(1, 120, n)
    revolving_util = rng.uniform(0, 1, n)

    base_pd = (
        0.35 * (1 - (credit_score - 300) / 550) +
        0.20 * dti +
        0.15 * prev_default +
        0.10 * revolving_util +
        0.08 * (interest_rate / 28) +
        0.05 * (1 - (income - 10000) / 290000) +
        rng.normal(0, 0.04, n)
    ).clip(0, 1)
    thr     = float(np.percentile(base_pd, 80))
    default = (base_pd > thr).astype(int)

    return pd.DataFrame({
        "credit_score":    credit_score,
        "annual_income":   income.astype(int),
        "loan_amount":     loan_amount.astype(int),
        "dti_ratio":       dti.round(3),
        "prev_default":    prev_default,
        "loan_term":       loan_term,
        "interest_rate":   interest_rate,
        "months_open":     months_open,
        "revolving_util":  revolving_util.round(3),
        "default":         default,
    })


def build_default_model(df: pd.DataFrame):
    feats = ["credit_score", "annual_income", "loan_amount", "dti_ratio",
             "prev_default", "loan_term", "interest_rate",
             "months_open", "revolving_util"]
    X, y = df[feats], df["default"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
    Xr, yr = SMOTE(random_state=SEED).fit_resample(Xtr_s, ytr)

    m = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.04,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1)
    m.fit(Xr, yr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, sv_g, Xte_s


# ── Módulo 03 — Transaction Fraud Detection ───────────────────────────────────
def gen_fraud_txn_data(n: int = 5000, fraud_rate: float = 0.04) -> pd.DataFrame:
    """Transacciones financieras con ~4% de fraude. Distribuciones distintas."""
    rng     = np.random.default_rng(SEED + 2)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    p_legit = np.array([0.01,0.01,0.01,0.01,0.01,0.02,0.04,0.06,
                        0.08,0.08,0.07,0.07,0.07,0.06,0.06,0.06,
                        0.06,0.06,0.05,0.04,0.03,0.02,0.02,0.01], dtype=float)
    p_legit /= p_legit.sum()

    p_fraud = np.array([0.08,0.09,0.09,0.09,0.08,0.07,0.04,0.03,
                        0.03,0.03,0.03,0.03,0.04,0.04,0.04,0.04,
                        0.04,0.04,0.04,0.04,0.04,0.04,0.04,0.05], dtype=float)
    p_fraud /= p_fraud.sum()

    legit = pd.DataFrame({
        "amount":       rng.exponential(120, n_legit).clip(1, 2000),
        "hour":         rng.choice(range(24), n_legit, p=p_legit),
        "distance_km":  rng.exponential(15, n_legit).clip(0, 200),
        "freq_day":     rng.integers(1, 6, n_legit),
        "merchant_cat": rng.choice([0,1,2,3,4], n_legit),
        "is_online":    rng.choice([0,1], n_legit, p=[0.6, 0.4]),
        "is_fraud":     0,
    })
    fraud = pd.DataFrame({
        "amount":       rng.exponential(600, n_fraud).clip(50, 9999),
        "hour":         rng.choice(range(24), n_fraud, p=p_fraud),
        "distance_km":  rng.exponential(200, n_fraud).clip(0, 5000),
        "freq_day":     rng.integers(5, 25, n_fraud),
        "merchant_cat": rng.choice([0,1,2,3,4], n_fraud),
        "is_online":    rng.choice([0,1], n_fraud, p=[0.25, 0.75]),
        "is_fraud":     1,
    })
    df = pd.concat([legit, fraud]).sample(frac=1, random_state=SEED)
    df["amount"] = df["amount"].round(2)
    return df.reset_index(drop=True)


def build_fraud_txn_model(df: pd.DataFrame):
    feats = ["amount", "hour", "distance_km", "freq_day",
             "merchant_cat", "is_online"]
    X, y = df[feats], df["is_fraud"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
    Xr, yr = SMOTE(random_state=SEED).fit_resample(Xtr_s, ytr)

    m = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=SEED, n_jobs=-1)
    m.fit(Xr, yr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)
    from sklearn.metrics import average_precision_score
    ap = average_precision_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    # RandomForest sklearn ≥1.4 devuelve (n, features, classes)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, ap, sv_g, Xte_s


# ── Módulo 04 — AML Anti-Money Laundering ─────────────────────────────────────
def gen_aml_data(n: int = 3000) -> pd.DataFrame:
    """Transacciones para AML. Tasa sospechosa ~8% via percentil 92."""
    rng = np.random.default_rng(SEED + 4)
    amount        = rng.exponential(3000, n).clip(10, 500000)
    freq          = rng.integers(1, 20, n)
    is_intl       = rng.choice([0, 1], n, p=[0.65, 0.35])
    prev_susp     = rng.choice([0, 1], n, p=[0.90, 0.10])
    cust_age      = rng.integers(18, 80, n)
    account_age_m = rng.integers(1, 240, n)
    structuring   = (amount % 10000 < 500).astype(int)

    base = (
        0.25 * (amount / 500000) +
        0.20 * (freq / 20) +
        0.15 * is_intl +
        0.20 * prev_susp +
        0.10 * structuring +
        0.05 * (1 - account_age_m / 240) +
        rng.normal(0, 0.06, n)
    ).clip(0, 1)
    thr        = float(np.percentile(base, 92))
    suspicious = (base >= thr).astype(int)

    return pd.DataFrame({
        "transaction_amount":  amount.round(2),
        "frequency_per_week":  freq,
        "is_international":    is_intl,
        "prev_suspicious":     prev_susp,
        "customer_age":        cust_age,
        "account_age_months":  account_age_m,
        "structuring_flag":    structuring,
        "is_suspicious":       suspicious,
    })


def build_aml_model(df: pd.DataFrame):
    feats = ["transaction_amount", "frequency_per_week", "is_international",
             "prev_suspicious", "customer_age", "account_age_months",
             "structuring_flag"]
    X, y = df[feats], df["is_suspicious"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1),
        use_label_encoder=False, eval_metric="logloss",
        random_state=SEED, n_jobs=-1)
    m.fit(Xtr_s, ytr)

    yte_np = np.array(yte, dtype=int)
    yp     = m.predict_proba(Xte_s)[:, 1]
    auc    = roc_auc_score(yte_np, yp)

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)
    sv_g = sv[1] if isinstance(sv, list) else (
        sv[:, :, 1] if np.array(sv).ndim == 3 else sv)

    return m, sc, feats, Xte, yte_np, yp, auc, sv_g, Xte_s


# ── Módulo 05 — Corporate Credit Rating (FUSIÓN) ─────────────────────────────
# Esta versión fusiona:
#   - La base del credit_risk_app (más features: revenue_growth, net_margin)
#   - El radar financiero comparativo de risksuite
RATING_LABELS_CREDIT = {1: "AAA", 2: "AA", 3: "A", 4: "BBB"}
RATING_COLORS_CREDIT  = {"AAA": "#16a34a", "AA": "#0ea5e9",
                          "A":   "#d97706", "BBB": "#dc2626"}


def gen_corporate_data(n: int = 2500) -> pd.DataFrame:
    """Ratios financieros corporativos para clasificación de rating."""
    rng = np.random.default_rng(SEED + 3)
    ratings = rng.choice([1, 2, 3, 4], n, p=[0.15, 0.25, 0.35, 0.25])
    means   = {
        1: (0.4, 0.12, 2.0, 5.0, 0.12, 0.08),
        2: (0.9, 0.08, 1.5, 3.5, 0.09, 0.06),
        3: (1.5, 0.05, 1.2, 2.5, 0.06, 0.04),
        4: (2.5, 0.02, 0.9, 1.5, 0.02, 0.01),
    }
    cols = {k: [] for k in
            ["dte","roa","cr","ic","npm","rg"]}
    for r in ratings:
        m = means[r]
        cols["dte"].append(float(np.clip(rng.normal(m[0], 0.15), 0.01, 5)))
        cols["roa"].append(float(np.clip(rng.normal(m[1], 0.02), -0.05, 0.25)))
        cols["cr"].append( float(np.clip(rng.normal(m[2], 0.15), 0.3, 4)))
        cols["ic"].append( float(np.clip(rng.normal(m[3], 0.50), 0.1, 12)))
        cols["npm"].append(float(np.clip(rng.normal(m[4], 0.02), -0.10, 0.40)))
        cols["rg"].append( float(np.clip(rng.normal(m[5], 0.03), -0.15, 0.30)))

    return pd.DataFrame({
        "debt_to_equity":    np.array(cols["dte"]).round(3),
        "return_on_assets":  np.array(cols["roa"]).round(4),
        "current_ratio":     np.array(cols["cr"]).round(3),
        "interest_coverage": np.array(cols["ic"]).round(3),
        "net_profit_margin": np.array(cols["npm"]).round(4),
        "revenue_growth":    np.array(cols["rg"]).round(4),
        "rating":            ratings,
        "rating_label":      [RATING_LABELS_CREDIT[r] for r in ratings],
    })


def build_rating_model(df: pd.DataFrame):
    feats = ["debt_to_equity", "return_on_assets", "current_ratio",
             "interest_coverage", "net_profit_margin", "revenue_growth"]
    X, y = df[feats], df["rating"] - 1   # 0-indexed para XGBoost multiclase
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED, stratify=y)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m = xgb.XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        use_label_encoder=False, eval_metric="mlogloss",
        num_class=4, random_state=SEED, n_jobs=-1)
    m.fit(Xtr_s, ytr)

    yp_raw  = m.predict(Xte_s) + 1        # back to 1-4
    yte_np  = np.array(yte, dtype=int) + 1
    acc     = float((yp_raw == yte_np).mean())

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)

    return m, sc, feats, Xte, yte_np, yp_raw, acc, sv, Xte_s


# ── Módulo 06 — Stress Test (Portafolio Bancario) ────────────────────────────
STRESS_SCENARIOS_BANK = {
    "Base (sin estrés)":         {"pd_mult": 1.0, "lgd_mult": 1.0, "color": "#16a34a"},
    "Recesión Leve":              {"pd_mult": 1.8, "lgd_mult": 1.2, "color": "#d97706"},
    "Crisis Financiera (2008)":   {"pd_mult": 3.5, "lgd_mult": 1.5, "color": "#ea580c"},
    "Crisis COVID (2020)":        {"pd_mult": 2.5, "lgd_mult": 1.3, "color": "#7c3aed"},
    "Escenario Adverso Extremo":  {"pd_mult": 5.0, "lgd_mult": 1.8, "color": "#dc2626"},
}


def gen_loan_portfolio(n: int = 500) -> pd.DataFrame:
    """Portafolio de préstamos para stress test bancario."""
    rng = np.random.default_rng(SEED + 5)
    asset_class = rng.choice(
        ["Hipotecario", "Consumo", "Corporativo", "PYME", "Auto"],
        n, p=[0.35, 0.25, 0.20, 0.12, 0.08])
    balance  = rng.exponential(80000, n).clip(5000, 2_000_000)
    pd_base  = rng.beta(2, 10, n)
    lgd      = rng.beta(3, 7, n)
    maturity = rng.integers(1, 25, n)

    return pd.DataFrame({
        "asset_class": asset_class,
        "balance":     balance.round(2),
        "pd_base":     pd_base.round(4),
        "lgd":         lgd.round(4),
        "maturity_yrs":maturity,
        "ead":         (balance * rng.uniform(0.8, 1.0, n)).round(2),
    })


def run_bank_stress(df: pd.DataFrame, scenario: str,
                    pd_override=None, lgd_override=None,
                    n_sim: int = 8000) -> dict:
    """Monte Carlo stress test sobre portafolio bancario."""
    s      = STRESS_SCENARIOS_BANK.get(scenario, STRESS_SCENARIOS_BANK["Base (sin estrés)"])
    pd_m   = pd_override  if pd_override  is not None else s["pd_mult"]
    lgd_m  = lgd_override if lgd_override is not None else s["lgd_mult"]

    stressed = df.copy()
    stressed["pd_stress"]  = (df["pd_base"] * pd_m).clip(0, 0.99)
    stressed["lgd_stress"] = (df["lgd"]     * lgd_m).clip(0, 0.99)
    stressed["el_base"]    = df["pd_base"]          * df["lgd"]            * df["ead"]
    stressed["el_stress"]  = stressed["pd_stress"]  * stressed["lgd_stress"]* df["ead"]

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
        "capital_req": var_99 * 1.06,
        "sim_losses": sim_losses,
    }
