"""Módulo 09 — Segmentación de Asegurados · K-Means + Elbow Method"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.helpers_shared import (GLOBAL_CSS, COLORS, GROUP_COLORS, hex_to_rgba, base_layout)
from utils.helpers_insurtech import (gen_insur_segment_data, build_insur_segment_model, SEG_COLORS_INSUR)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
COLOR = GROUP_COLORS["insurtech"]

with st.sidebar:
    st.markdown("### ⚙️ Parámetros")
    k = st.slider("Número de segmentos (k)", 2, 8, 4)

@st.cache_data(show_spinner="Ejecutando K-Means…")
def load(k_val):
    df = gen_insur_segment_data(3000)
    km, sc, feats, labels, Xs, inertias = build_insur_segment_model(df, k_val)
    df["cluster"] = labels
    order = df.groupby("cluster")["annual_premium"].mean().sort_values(ascending=False).index.tolist()
    names = (list(SEG_COLORS_INSUR.keys())[:k_val] +
             [f"Seg-{i+1}" for i in range(max(0, k_val-4))])
    name_map = {cl: names[i] for i, cl in enumerate(order)}
    df["segment"] = df["cluster"].map(name_map)
    return df, km, sc, feats, Xs, inertias, name_map

df, km, sc, feats, Xs, inertias, name_map = load(k)
seg_order = [s for s in SEG_COLORS_INSUR if s in df["segment"].unique()] + \
            [s for s in df["segment"].unique() if s not in SEG_COLORS_INSUR]

st.markdown("# 🎯 Segmentación de Asegurados")
st.markdown("**K-Means** sobre comportamiento de asegurados — segmentos accionables para estrategias diferenciadas.")
st.markdown("---")
seg_counts = df["segment"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Asegurados", f"{len(df):,}"); c2.metric("Segmentos", str(k))
c3.metric("Variables", str(len(feats))); c4.metric("Inercia", f"{km.inertia_:,.0f}")

st.markdown("---")
ca, cb = st.columns(2)
with ca:
    fig_e = go.Figure(go.Scatter(x=list(range(2,9)), y=inertias, mode="lines+markers",
        line=dict(color=COLOR, width=2.5), marker=dict(size=8, color=COLOR)))
    fig_e.add_vline(x=k, line_dash="dash", line_color=COLORS["danger"])
    fig_e.update_layout(title="Método del Codo", xaxis_title="k", yaxis_title="Inercia",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=44,l=60,r=24))
    st.plotly_chart(fig_e, use_container_width=True)
with cb:
    fig_pie = go.Figure(go.Pie(
        labels=seg_counts.index, values=seg_counts.values,
        marker_colors=[SEG_COLORS_INSUR.get(s, COLORS["neutral"]) for s in seg_counts.index],
        hole=0.42, textinfo="label+percent"))
    fig_pie.update_layout(title="Distribución por Segmento", height=370,
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=20,l=20,r=20))
    st.plotly_chart(fig_pie, use_container_width=True)

profile = df.groupby("segment")[feats].mean().round(2).join(df.groupby("segment").size().rename("n"))
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🧩 Perfiles</div>', unsafe_allow_html=True)
cols_c = st.columns(min(k, 4))
for col, seg in zip(cols_c, seg_order):
    if seg not in profile.index: continue
    row = profile.loc[seg]; color = SEG_COLORS_INSUR.get(seg, COLORS["neutral"])
    with col:
        st.markdown(f"""<div style='background:{hex_to_rgba(color,.07)};border:2px solid {color};
             border-radius:12px;padding:14px'>
          <div style='font-size:1rem;font-weight:700;color:{color}'>{seg}</div>
          <div style='font-size:11px;color:#94a3b8'>{int(row.n):,} asegurados</div>
          <hr style='border-color:{color};opacity:.25;margin:6px 0'>
          <div style='font-size:12px;line-height:2'>
            💰 Prima: ${row.annual_premium:,.0f}<br>
            📊 Loss ratio: {row.loss_ratio:.1%}<br>
            🎂 Edad: {row.age:.0f}<br>
            📦 Productos: {row.num_products:.1f}<br>
            🏥 Siniestros: {row.num_claims:.1f}<br>
            ⏳ Antigüedad: {row.years_as_client:.0f}a
          </div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
feat_sel = st.selectbox("Variable a analizar", feats, format_func=lambda x: x.replace("_"," ").title())
fig_box = px.box(df, x="segment", y=feat_sel, color="segment",
    color_discrete_map=SEG_COLORS_INSUR, category_orders={"segment": seg_order}, points="outliers",
    title=f"Distribución de {feat_sel.replace('_',' ').title()} por Segmento")
fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=44,b=44,l=60,r=20))
st.plotly_chart(fig_box, use_container_width=True)

st.markdown("---")
st.markdown('<div class="section-title" style="border-left-color:#7c3aed">🔍 Clasificar Asegurado</div>', unsafe_allow_html=True)
with st.form("seg_form"):
    s1, s2, s3 = st.columns(3)
    with s1:
        n_p = st.number_input("Prima anual ($)", 500, 80000, 12000, step=500)
        n_l = st.slider("Loss ratio histórico", 0.01, 0.99, 0.10, step=0.01)
    with s2:
        n_a = st.slider("Edad", 18, 80, 40); n_pr = st.slider("Productos", 1, 6, 2)
    with s3:
        n_c = st.slider("Siniestros", 0, 10, 0); n_y = st.slider("Años como cliente", 1, 25, 3)
    seg_sub = st.form_submit_button("🎯 Asignar segmento", use_container_width=True, type="primary")

if seg_sub:
    new_X   = sc.transform([[n_p, n_l, n_a, n_pr, n_c, n_y]])
    cl_pred = int(km.predict(new_X)[0])
    seg_pred= name_map.get(cl_pred, f"Seg {cl_pred}")
    color_p = SEG_COLORS_INSUR.get(seg_pred, COLORS["neutral"])
    dists   = km.transform(new_X)[0]
    sp1, sp2 = st.columns([1, 2])
    with sp1:
        st.markdown(f"""<div style='background:{hex_to_rgba(color_p,.10)};border:3px solid {color_p};
             border-radius:14px;padding:24px;text-align:center'>
          <div style='font-size:.85rem;color:#94a3b8;font-weight:600'>SEGMENTO ASIGNADO</div>
          <div style='font-size:2.2rem;font-weight:900;color:{color_p};margin:8px 0'>{seg_pred}</div>
        </div>""", unsafe_allow_html=True)
    with sp2:
        dist_df = pd.DataFrame({"Segmento": [name_map.get(i,f"Seg{i}") for i in range(k)],
                                 "Distancia": dists.round(3)}).sort_values("Distancia")
        fig_d = go.Figure(go.Bar(x=dist_df["Segmento"], y=dist_df["Distancia"],
            marker_color=[SEG_COLORS_INSUR.get(s, COLORS["neutral"]) for s in dist_df["Segmento"]]))
        fig_d.update_layout(title="Distancia a cada centroide",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=44,b=44,l=60,r=20))
        st.plotly_chart(fig_d, use_container_width=True)
