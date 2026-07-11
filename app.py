from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import scatter, variance_chart
from src.data_processing import add_profiles, aggregate_districts, apply_filters, read_sidpol
from src.dimensionality_reduction import run_pca, run_tsne

ROOT = Path(__file__).parent
CSV = ROOT / "sidpol_analitico_final.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

st.set_page_config(page_title="Perfiles territoriales SIDPOL", page_icon="📊", layout="wide")
st.markdown("""<style>.block-container{padding-top:1.4rem;max-width:1500px}.stMetric{background:#f5f7fb;padding:12px;border-radius:10px}</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Cargando SIDPOL…")
def load(): return read_sidpol(str(CSV))

@st.cache_data(show_spinner="Construyendo perfiles territoriales…")
def build(data, years, dep, prov, dist):
    filtered = apply_filters(data, years, dep, prov, dist)
    agg, props = aggregate_districts(filtered)
    return add_profiles(agg) if not agg.empty else agg, props

@st.cache_data(show_spinner="Calculando PCA…")
def cached_pca(agg, props): return run_pca(agg, props)

@st.cache_data(show_spinner="Calculando t-SNE…")
def cached_tsne(pca_df, x, perplexity): return run_tsne(pca_df, x, perplexity)

st.sidebar.title("Navegación y filtros")
page = st.sidebar.radio("Sección", ["Inicio", "PCA", "t-SNE", "Comparación", "Conclusiones del análisis"])
try: raw = load()
except Exception as exc:
    st.error(f"No se pudo cargar el CSV: {exc}"); st.stop()

years_all = sorted(raw.anio.dropna().astype(int).unique())
years = st.sidebar.multiselect("Años", years_all, default=years_all)
scope = raw[raw.anio.isin(years)] if years else raw.iloc[0:0]
deps = sorted(scope.departamento.dropna().unique())
dep = st.sidebar.selectbox("Departamento", ["Todos", *deps])
scope2 = scope if dep == "Todos" else scope[scope.departamento.eq(dep)]
provs = sorted(scope2.provincia.dropna().unique())
prov = st.sidebar.selectbox("Provincia", ["Todas", *provs])
scope3 = scope2 if prov == "Todas" else scope2[scope2.provincia.eq(prov)]
dists = sorted(scope3.distrito.dropna().unique())
dist = st.sidebar.selectbox("Distrito", ["Todos", *dists])

if not years: st.warning("Selecciona al menos un año."); st.stop()
agg, prop_cols = build(raw, tuple(years), dep, prov, dist)
if len(agg) < 4: st.warning("El filtro debe incluir al menos 4 distritos para aplicar PCA y t-SNE."); st.stop()

st.title("Perfiles territoriales de denuncias y capacidad policial")
st.caption("SIDPOL, 2018–septiembre de 2025 · Complemento analítico del dashboard principal en Tableau")

if page == "Inicio":
    st.subheader("Pregunta analítica")
    st.info("¿Cómo han evolucionado las denuncias registradas en el SIDPOL por tipo de hecho y territorio entre 2018 y septiembre de 2025, y cómo se relacionan con la distribución de policías y comisarías en el Perú?")
    st.write("El dashboard principal y la exploración temporal se encuentran en Tableau. Esta aplicación no los reemplaza: amplía el análisis identificando perfiles territoriales similares y posibles brechas entre incidencia y capacidad policial mediante PCA y t-SNE.")
    a,b,c,d = st.columns(4)
    a.metric("Distritos", f"{len(agg):,}"); b.metric("Denuncias", f"{agg.denuncias.sum():,.0f}"); c.metric("Años", len(years)); d.metric("Tipos principales", len(prop_cols))
    st.subheader("Criterio de conteo")
    st.write("Las denuncias se suman exclusivamente en `PRINCIPALES_TIPOS`, el nivel de tipo principal encontrado en la base. Esto evita duplicarlas con las filas de modalidades y detalle.")
    st.dataframe(agg.head(20), use_container_width=True, hide_index=True)
    st.stop()

try: pca_df, loadings, variance, features, log_cols, x = cached_pca(agg, prop_cols)
except Exception as exc: st.error(str(exc)); st.stop()
color = st.sidebar.selectbox("Colorear por", ["perfil_riesgo", "departamento", "nivel_criminalidad"])

def pca_section():
    left,right = st.columns([1.2,1])
    left.plotly_chart(scatter(pca_df,"PC1","PC2",color,"PCA: perfiles distritales"), use_container_width=True)
    right.plotly_chart(variance_chart(variance.head(min(10,len(variance)))), use_container_width=True)
    st.write(f"PC1 explica **{variance.varianza.iloc[0]:.1%}** y PC2 **{variance.varianza.iloc[1]:.1%}** de la variación estandarizada.")
    for pc in ["PC1","PC2"]:
        top = loadings.assign(abs=lambda z:z[pc].abs()).nlargest(3,"abs")
        st.write(f"**{pc}:** está definido sobre todo por " + ", ".join(f"{r.variable} ({r[pc]:+.2f})" for _,r in top.iterrows()) + ". El signo indica la dirección, no que sea buena o mala.")
    st.subheader("Loadings")
    st.dataframe(loadings.sort_values("PC1", key=abs, ascending=False), use_container_width=True, hide_index=True)
    st.caption("Variables usadas: " + ", ".join(features) + ". Transformación log1p: " + (", ".join(log_cols) or "ninguna") + ". Nulos: mediana; luego StandardScaler.")
    st.subheader("Distritos más alejados del perfil medio")
    st.dataframe(pca_df.nlargest(15,"distancia_pca")[["departamento","provincia","distrito","PC1","PC2","distancia_pca","tasa_denuncias_100k","policias_por_100k_ref_2025","perfil_riesgo"]], hide_index=True, use_container_width=True)
    csv=pca_df.to_csv(index=False).encode("utf-8-sig"); st.download_button("Descargar resultados PCA",csv,"resultados_pca.csv","text/csv")

if page == "PCA": pca_section()
else:
    max_perp=max(2,min(50,len(agg)-1)); default=min(30,max_perp)
    perplexity=st.sidebar.slider("Perplejidad t-SNE",2,max_perp,default)
    tsne_df,safe=cached_tsne(pca_df,x,perplexity)
    if page == "t-SNE":
        st.plotly_chart(scatter(tsne_df,"TSNE1","TSNE2",color,"t-SNE: vecindarios territoriales"),use_container_width=True)
        st.info(f"Perplejidad efectiva: {safe:g}; random_state=42. t-SNE preserva vecindarios locales: la cercanía sugiere perfiles parecidos, pero las distancias globales y los ejes no tienen interpretación sustantiva exacta.")
        st.download_button("Descargar resultados t-SNE",tsne_df.to_csv(index=False).encode("utf-8-sig"),"resultados_tsne.csv","text/csv")
    elif page == "Comparación":
        a,b=st.columns(2); a.plotly_chart(scatter(pca_df,"PC1","PC2",color,"PCA"),use_container_width=True); b.plotly_chart(scatter(tsne_df,"TSNE1","TSNE2",color,"t-SNE"),use_container_width=True)
        st.write("PCA revela qué variables explican las diferencias globales; t-SNE resalta grupos locales. Los colores coincidentes permiten contrastar perfiles en ambos métodos.")
        st.dataframe(tsne_df.nlargest(20,"distancia_pca")[["departamento","provincia","distrito","perfil_riesgo","PC1","PC2","TSNE1","TSNE2","distancia_pca"]],hide_index=True,use_container_width=True)
    else:
        st.subheader("Conclusiones calculadas para la selección")
        high=agg.nlargest(10,"tasa_denuncias_100k")
        gaps=agg[agg.perfil_riesgo.eq("Brecha de cobertura")].nlargest(10,"tasa_denuncias_100k")
        topvars=loadings.assign(importancia=lambda z:np.sqrt(z.PC1**2+z.PC2**2)).nlargest(5,"importancia")
        st.write(f"Los perfiles de mayor incidencia se concentran en **{', '.join(high.distrito.head(5))}**, que presentan las mayores tasas anuales promedio del período filtrado.")
        st.write(f"Se detectaron **{len(agg[agg.perfil_riesgo.eq('Brecha de cobertura')])} distritos** por encima de la mediana de incidencia y por debajo de la mediana de policías por 100 mil habitantes. Los casos prioritarios por tasa son **{', '.join(gaps.distrito.head(5)) or 'ninguno'}**.")
        st.write("Las variables con mayor contribución conjunta a PC1–PC2 son: **" + ", ".join(topvars.variable) + "**.")
        counts=agg.perfil_riesgo.value_counts(); st.write("Los grupos territoriales calculados contienen: " + "; ".join(f"{k}: {v} distritos" for k,v in counts.items()) + ".")
        st.write("Estas señales complementan Tableau: el dashboard conserva la evolución temporal y el detalle descriptivo, mientras PCA explica diferencias multivariadas y t-SNE permite reconocer vecindarios de distritos comparables.")
        st.subheader("Territorios con posible brecha")
        st.dataframe(gaps[["departamento","provincia","distrito","tasa_denuncias_100k","policias_por_100k_ref_2025","comisarias_por_100k_ref_2020","denuncias"]],hide_index=True,use_container_width=True)

# Exportaciones reproducibles de la última selección calculada.
pca_df.to_csv(OUT / "resultados_pca.csv", index=False, encoding="utf-8-sig")
if 'tsne_df' in locals(): tsne_df.to_csv(OUT / "resultados_tsne.csv", index=False, encoding="utf-8-sig")
