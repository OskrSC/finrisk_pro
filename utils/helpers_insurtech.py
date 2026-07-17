"""
utils/helpers_insurtech.py — FinRisk Pro
==========================================
Dominio: InsurTech / Seguros (Grupo B, módulos 07–10)
Cubre: Pricing de Pólizas, Fraude en Siniestros,
       Segmentación de Asegurados, Wealth Advisor
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import shap

from utils.helpers_shared import SEED

np.random.seed(SEED)

# ── Constantes de dominio ─────────────────────────────────────────────────────
HEALTH_MAP   = {"Excelente": 0, "Buena": 1, "Regular": 2, "Mala": 3}
COVERAGE_MAP = {"Básica": 0, "Estándar": 1, "Premium": 2}
SMOKER_MAP   = {"No fumador": 0, "Exfumador": 1, "Fumador": 2}
CLAIM_TYPE_MAP = {"Accidente": 0, "Incendio": 1, "Robo": 2, "Salud": 3}
LOCATION_MAP   = {"Urbana": 0, "Suburbana": 1, "Rural": 2}

STRATEGY_MAP    = {1: "Conservadora", 2: "Balanceada", 3: "Agresiva"}
STRATEGY_COLORS = {"Conservadora": "#16a34a", "Balanceada": "#0ea5e9",
                   "Agresiva": "#dc2626"}
STRATEGY_ALLOC  = {
    "Conservadora": {"Deuda gob.": 50, "Bonos corp.": 25,
                     "Renta variable": 15, "Efectivo": 10},
    "Balanceada":   {"Deuda gob.": 30, "Bonos corp.": 20,
                     "Renta variable": 40, "Efectivo": 10},
    "Agresiva":     {"Deuda gob.": 10, "Bonos corp.": 15,
                     "Renta variable": 65, "Efectivo": 10},
}
STRATEGY_RETURN = {"Conservadora": 0.06, "Balanceada": 0.09, "Agresiva": 0.13}
STRATEGY_VOL    = {"Conservadora": 0.04, "Balanceada": 0.10, "Agresiva": 0.20}


# ── Módulo 07 — Insurance Pricing ────────────────────────────────────────────
def gen_insurance_data(n: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 10)
    age      = rng.integers(18, 75, n)
    health   = rng.choice(list(HEALTH_MAP.keys()), n, p=[0.30, 0.40, 0.20, 0.10])
    coverage = rng.choice(list(COVERAGE_MAP.keys()), n, p=[0.35, 0.45, 0.20])
    claims   = rng.integers(0, 6, n)
    smoker   = rng.choice(list(SMOKER_MAP.keys()), n, p=[0.65, 0.15, 0.20])
    bmi      = rng.normal(26, 5, n).clip(16, 50).round(1)
    deps     = rng.integers(0, 5, n)
    region   = rng.choice(["Norte", "Centro", "Sur", "CDMX"], n,
                           p=[0.25, 0.25, 0.20, 0.30])
    region_enc = {"Norte": 0, "Centro": 1, "Sur": 2, "CDMX": 3}

    premium = (
        age * 28 +
        np.array([HEALTH_MAP[h] for h in health]) * 850 +
        np.array([COVERAGE_MAP[c] for c in coverage]) * 1200 +
        claims * 420 +
        np.array([SMOKER_MAP[s] for s in smoker]) * 750 +
        (bmi - 22).clip(0) * 65 +
        deps * 180 +
        rng.normal(0, 300, n)
    ).clip(800, 25000)

    return pd.DataFrame({
        "age": age, "bmi": bmi, "dependents": deps,
        "health_status":  health,
        "health_enc":     [HEALTH_MAP[h] for h in health],
        "coverage_type":  coverage,
        "coverage_enc":   [COVERAGE_MAP[c] for c in coverage],
        "smoker_status":  smoker,
        "smoker_enc":     [SMOKER_MAP[s] for s in smoker],
        "prev_claims":    claims,
        "region":         region,
        "region_enc":     [region_enc[r] for r in region],
        "premium":        premium.round(2),
    })


def build_pricing_model(df: pd.DataFrame):
    feats = ["age", "bmi", "dependents", "health_enc", "coverage_enc",
             "smoker_enc", "prev_claims", "region_enc"]
    X, y = df[feats], df["premium"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           random_state=SEED)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1)
    m.fit(Xtr_s, ytr)

    yte_np = np.array(yte, dtype=float)
    yp     = m.predict(Xte_s)
    mae    = float(np.abs(yte_np - yp).mean())
    mape   = float((np.abs((yte_np - yp) / yte_np)).mean())
    r2     = float(r2_score(yte_np, yp))

    exp = shap.TreeExplainer(m)
    sv  = exp.shap_values(Xte_s)

    return m, sc, feats, Xte, yte_np, yp, mae, mape, r2, sv, Xte_s


# ── Módulo 08 — Claims Fraud Detection ───────────────────────────────────────
def gen_claims_data(n: int = 5000, fraud_rate: float = 0.08) -> pd.DataFrame:
    rng     = np.random.default_rng(SEED + 11)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    legit = pd.DataFrame({
        "claim_amount":   rng.exponential(4500, n_legit).clip(100, 80000),
        "claim_type":     rng.choice(list(CLAIM_TYPE_MAP.keys()), n_legit),
        "customer_age":   rng.integers(22, 72, n_legit),
        "prev_claims":    rng.integers(0, 4, n_legit),
        "location":       rng.choice(list(LOCATION_MAP.keys()), n_legit,
                                      p=[0.50, 0.30, 0.20]),
        "days_to_report": rng.integers(0, 30, n_legit),
        "num_witnesses":  rng.integers(0, 5, n_legit),
        "is_fraud": 0,
    })
    fraud = pd.DataFrame({
        "claim_amount":   rng.exponential(9000, n_fraud).clip(500, 150000),
        "claim_type":     rng.choice(list(CLAIM_TYPE_MAP.keys()), n_fraud),
        "customer_age":   rng.integers(22, 72, n_fraud),
        "prev_claims":    rng.integers(2, 8, n_fraud),
        "location":       rng.choice(list(LOCATION_MAP.keys()), n_fraud,
                                      p=[0.35, 0.35, 0.30]),
        "days_to_report": rng.integers(15, 90, n_fraud),
        "num_witnesses":  rng.integers(0, 2, n_fraud),
        "is_fraud": 1,
    })
    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=SEED)
    df["claim_type_enc"] = df["claim_type"].map(CLAIM_TYPE_MAP)
    df["location_enc"]   = df["location"].map(LOCATION_MAP)
    df["claim_amount"]   = df["claim_amount"].round(2)
    return df.reset_index(drop=True)


def build_claims_fraud_model(df: pd.DataFrame):
    feats = ["claim_amount", "claim_type_enc", "customer_age", "prev_claims",
             "location_enc", "days_to_report", "num_witnesses"]
    X, y = df[feats], df["is_fraud"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           stratify=y, random_state=SEED)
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


# ── Módulo 09 — Customer Segmentation (Asegurados) ───────────────────────────
SEG_COLORS_INSUR = {
    "Alto Valor": "#7c3aed", "Activo":   "#0ea5e9",
    "Básico":     "#d97706", "Riesgoso": "#dc2626",
}


def gen_insur_segment_data(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 12)
    cluster_params = {
        "Alto Valor": (35000, 0.05, 48, 4.2, 1.2),
        "Activo":     (12000, 0.12, 38, 2.8, 0.6),
        "Básico":     (5000,  0.08, 55, 1.5, 0.3),
        "Riesgoso":   (8000,  0.22, 42, 2.0, 1.8),
    }
    sizes = {"Alto Valor": int(n*.15), "Activo": int(n*.35),
             "Básico":     int(n*.35), "Riesgoso": n - int(n*.85)}
    rows = []
    for seg, (pm, loss, age, prods, claims) in cluster_params.items():
        sz = sizes[seg]
        rows.append(pd.DataFrame({
            "annual_premium":  rng.normal(pm, pm*.2, sz).clip(500),
            "loss_ratio":      rng.normal(loss, loss*.3, sz).clip(0.01, 0.99),
            "age":             rng.normal(age, 8, sz).clip(18, 80).round().astype(int),
            "num_products":    rng.normal(prods, .5, sz).clip(1, 6).round().astype(int),
            "num_claims":      rng.normal(claims, .5, sz).clip(0).round().astype(int),
            "years_as_client": rng.integers(1, 25, sz),
            "true_segment":    seg,
        }))
    return pd.concat(rows, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)


def build_insur_segment_model(df: pd.DataFrame, k: int = 4):
    feats = ["annual_premium", "loss_ratio", "age",
             "num_products", "num_claims", "years_as_client"]
    sc = StandardScaler()
    Xs = sc.fit_transform(df[feats])
    km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
    labels   = km.fit_predict(Xs)
    inertias = [
        KMeans(n_clusters=ki, random_state=SEED, n_init=10).fit(Xs).inertia_
        for ki in range(2, 9)
    ]
    return km, sc, feats, labels, Xs, inertias


# ── Módulo 10 — Wealth Advisor ────────────────────────────────────────────────
def gen_wealth_data(n: int = 2000) -> pd.DataFrame:
    rng   = np.random.default_rng(SEED + 13)
    age   = rng.integers(22, 70, n)
    inc   = rng.normal(80000, 30000, n).clip(15000, 600000)
    risk  = rng.choice([1, 2, 3], n, p=[0.30, 0.45, 0.25])
    hor   = rng.integers(1, 30, n)
    deps  = rng.integers(0, 5, n)
    debt  = rng.uniform(0, 0.60, n)
    exp   = rng.choice([1, 2, 3], n, p=[0.25, 0.50, 0.25])

    raw   = (0.35*risk + 0.20*(hor/30)*3 + 0.20*exp +
             0.15*(1-debt)*3 + 0.10*(1-deps/5)*3)
    strat = np.where(raw < 1.8, 1, np.where(raw < 2.4, 2, 3))

    return pd.DataFrame({
        "age": age, "income": inc.round(0).astype(int),
        "risk_tolerance": risk, "horizon_years": hor,
        "dependents": deps, "debt_ratio": debt.round(3),
        "invest_experience": exp, "strategy": strat,
        "strategy_label": [STRATEGY_MAP[s] for s in strat],
    })


def build_wealth_model(df: pd.DataFrame):
    feats = ["age", "income", "risk_tolerance", "horizon_years",
             "dependents", "debt_ratio", "invest_experience"]
    X, y = df[feats], df["strategy"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                           stratify=y, random_state=SEED)
    sc = StandardScaler()
    Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)

    m   = KNeighborsClassifier(n_neighbors=7, metric="euclidean")
    m.fit(Xtr_s, ytr)

    yte_np = np.array(yte, dtype=int)
    yp_np  = np.array(m.predict(Xte_s), dtype=int)
    acc    = float((yp_np == yte_np).mean())

    return m, sc, feats, Xte, yte_np, yp_np, acc
