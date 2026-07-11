from pathlib import Path

import numpy as np
import streamlit as st

from src.charts import (
    capacity_scatter,
    gap_chart,
    monthly_chart,
    ranking_chart,
    scatter,
    territory_map,
    variance_chart,
)
from src.data_processing import (
    add_profiles,
    aggregate_districts,
    apply_filters,
    descriptive_tables,
    principal_types,
    read_sidpol,
)
from src.dimensionality_reduction import run_pca, run_tsne

ROOT = Path(__file__).parent
CSV = ROOT / "sidpol_analitico_final.csv"

st.set_page_config(page_title="Dashboard SIDPOL", page_icon="📊", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px;}
    [data-testid="stSidebar"] {background: #F7F9FC;}
    [data-testid="stMetric"] {background: white; border: 1px solid #E5EAF0; padding: 14px;
        border-radius: 4px; box-shadow: 0 1px 3px rgba(15,23,42,.05);}
    [data-testid="stMetricValue"] {color: #26364A;}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
        color: #5B6675 !important; opacity: 1 !important;
    }
    h1, h2, h3 {color: #26364A; font-weight: 400;}
    .sidpol-subtitle {color:#667085; margin-top:-12px; margin-bottom:12px;}
    .reference-note {background:#F7F9FC; border-left:4px solid #4E79A7; padding:10px 14px;
        color:#52606D; margin:8px 0 18px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Cargando datos SIDPOL…")
def load_data():
    return read_sidpol(str(CSV))


@st.cache_data(show_spinner="Construyendo perfiles territoriales…")
def build_profiles(data, years, tipos, departamento, provincia, distrito):
    filtered = apply_filters(data, years, tipos, departamento, provincia, distrito)
    aggregated, proportions = aggregate_districts(filtered)
    if not aggregated.empty:
        aggregated = add_profiles(aggregated)
    return filtered, aggregated, proportions


@st.cache_data(show_spinner="Calculando componentes principales…")
def cached_pca(aggregated, proportions):
    return run_pca(aggregated, proportions)


@st.cache_data(show_spinner="Calculando t-SNE…")
def cached_tsne(pca_df, matrix, perplexity):
    return run_tsne(pca_df, matrix, perplexity)


try:
    raw = load_data()
    principal = principal_types(raw)
except Exception as exc:
    st.error(f"No se pudo cargar el dataset: {exc}")
    st.stop()

st.sidebar.title("SIDPOL")
page = st.sidebar.radio(
    "Navegación",
    ["Dashboard general", "PCA", "t-SNE", "Comparación", "Conclusiones"],
)
st.sidebar.divider()
st.sidebar.subheader("Filtros globales")

available_years = sorted(principal["anio"].dropna().astype(int).unique())
default_year = [available_years[-1]] if available_years else []
years = st.sidebar.multiselect("Año", available_years, default=default_year)
year_scope = principal[principal["anio"].isin(years)] if years else principal.iloc[0:0]

available_types = sorted(year_scope["tipo"].dropna().astype(str).unique())
types = st.sidebar.multiselect("Tipo de delito", available_types, default=available_types)
type_scope = year_scope[year_scope["tipo"].isin(types)] if types else year_scope.iloc[0:0]

departments = sorted(type_scope["departamento"].dropna().astype(str).unique())
department = st.sidebar.selectbox("Departamento", ["Todos", *departments])
department_scope = type_scope if department == "Todos" else type_scope[type_scope["departamento"].eq(department)]

provinces = sorted(department_scope["provincia"].dropna().astype(str).unique())
province = st.sidebar.selectbox("Provincia", ["Todas", *provinces])
province_scope = department_scope if province == "Todas" else department_scope[department_scope["provincia"].eq(province)]

districts = sorted(province_scope["distrito"].dropna().astype(str).unique())
district = st.sidebar.selectbox("Distrito", ["Todos", *districts])

if not years or not types:
    st.warning("Selecciona al menos un año y un tipo de delito.")
    st.stop()

filtered, agg, prop_cols = build_profiles(
    raw, tuple(years), tuple(types), department, province, district
)
if agg.empty:
    st.warning("No hay datos para los filtros seleccionados.")
    st.stop()

st.title("Análisis SIDPOL: incidencia delictiva y brecha operativa policial")
st.markdown(
    '<div class="sidpol-subtitle">Denuncias registradas 2018–septiembre de 2025, '
    "normalizadas por población y contrastadas con efectivos policiales y comisarías.</div>",
    unsafe_allow_html=True,
)

PLOT_CONFIG = {"displaylogo": False, "responsive": True}


def render_dashboard():
    monthly, ranking = descriptive_tables(filtered)
    critical = agg[agg["perfil_riesgo"].str.startswith("Crítico")]
    total = float(agg["denuncias"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total denuncias", f"{total:,.0f}")
    k2.metric("Distritos analizados", f"{len(agg):,}")
    k3.metric("Distritos críticos", f"{len(critical):,}")
    k4.metric("Tasa mediana anual", f"{agg['tasa_denuncias_100k'].median():,.1f}")

    left, right = st.columns([1.45, 1.15])
    left.plotly_chart(monthly_chart(monthly), use_container_width=True, config=PLOT_CONFIG, theme=None)
    right.plotly_chart(ranking_chart(ranking), use_container_width=True, config=PLOT_CONFIG, theme=None)

    map_col, scatter_col = st.columns([1, 1])
    map_col.plotly_chart(territory_map(agg), use_container_width=True, config=PLOT_CONFIG, theme=None)
    scatter_col.plotly_chart(capacity_scatter(agg), use_container_width=True, config=PLOT_CONFIG, theme=None)
    st.plotly_chart(gap_chart(agg), use_container_width=True, config=PLOT_CONFIG, theme=None)
    st.markdown(
        '<div class="reference-note">La capacidad policial utiliza efectivos de referencia 2025; '
        "las comisarías corresponden a la referencia 2020. Las tasas se anualizan según los meses "
        "incluidos en la selección.</div>",
        unsafe_allow_html=True,
    )


if page == "Dashboard general":
    render_dashboard()
    st.stop()

if len(agg) < 4:
    st.warning(
        "La selección debe contener al menos 4 distritos para ejecutar PCA y t-SNE. "
        "Amplía el filtro geográfico."
    )
    st.stop()

try:
    pca_df, loadings, variance, features, log_cols, matrix = cached_pca(agg, prop_cols)
except Exception as exc:
    st.error(f"No se pudo calcular PCA: {exc}")
    st.stop()

color = st.sidebar.selectbox(
    "Colorear puntos por", ["perfil_riesgo", "departamento", "nivel_criminalidad"]
)


def render_pca():
    chart_col, variance_col = st.columns([1.25, 1])
    chart_col.plotly_chart(
        scatter(pca_df, "PC1", "PC2", color, "PCA: perfiles distritales"),
        use_container_width=True,
        config=PLOT_CONFIG,
        theme=None,
    )
    variance_col.plotly_chart(
        variance_chart(variance.head(min(10, len(variance)))),
        use_container_width=True,
        config=PLOT_CONFIG,
        theme=None,
    )
    st.info(
        f"PC1 explica {variance['varianza'].iloc[0]:.1%} y PC2 "
        f"{variance['varianza'].iloc[1]:.1%} de la variación estandarizada."
    )
    summaries = []
    for component in ["PC1", "PC2"]:
        top = loadings.assign(importancia=loadings[component].abs()).nlargest(3, "importancia")
        text = ", ".join(f"{row.variable} ({row[component]:+.2f})" for _, row in top.iterrows())
        summaries.append(f"**{component}:** {text}")
    st.markdown("  \n".join(summaries))

    st.subheader("Cargas de las variables")
    st.dataframe(
        loadings.sort_values("PC1", key=abs, ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Variables utilizadas: " + ", ".join(features) + ". Transformación log1p: "
        + (", ".join(log_cols) if log_cols else "ninguna")
        + ". Nulos imputados con la mediana y variables estandarizadas."
    )
    st.subheader("Distritos más alejados del perfil medio")
    columns = [
        "departamento", "provincia", "distrito", "PC1", "PC2", "distancia_pca",
        "tasa_denuncias_100k", "policias_por_100k_ref_2025", "perfil_riesgo",
    ]
    st.dataframe(pca_df.nlargest(15, "distancia_pca")[columns], hide_index=True, use_container_width=True)
    st.download_button(
        "Descargar resultados PCA",
        pca_df.to_csv(index=False).encode("utf-8-sig"),
        "resultados_pca.csv",
        "text/csv",
    )


if page == "PCA":
    render_pca()
    st.stop()

max_perplexity = max(2, min(50, len(agg) - 1))
perplexity = st.sidebar.slider("Perplejidad t-SNE", 2, max_perplexity, min(30, max_perplexity))
try:
    tsne_df, effective_perplexity = cached_tsne(pca_df, matrix, perplexity)
except Exception as exc:
    st.error(f"No se pudo calcular t-SNE: {exc}")
    st.stop()

if page == "t-SNE":
    st.plotly_chart(
        scatter(tsne_df, "TSNE1", "TSNE2", color, "t-SNE: vecindarios territoriales"),
        use_container_width=True,
        config=PLOT_CONFIG,
        theme=None,
    )
    st.info(
        f"Perplejidad efectiva: {effective_perplexity:g}; random_state=42. "
        "La cercanía representa perfiles locales similares; los ejes y las distancias globales "
        "no tienen interpretación sustantiva directa."
    )
    st.download_button(
        "Descargar resultados t-SNE",
        tsne_df.to_csv(index=False).encode("utf-8-sig"),
        "resultados_tsne.csv",
        "text/csv",
    )
elif page == "Comparación":
    pca_col, tsne_col = st.columns(2)
    pca_col.plotly_chart(scatter(pca_df, "PC1", "PC2", color, "PCA"), use_container_width=True, config=PLOT_CONFIG, theme=None)
    tsne_col.plotly_chart(scatter(tsne_df, "TSNE1", "TSNE2", color, "t-SNE"), use_container_width=True, config=PLOT_CONFIG, theme=None)
    st.info(
        "PCA resume diferencias globales e identifica qué variables las explican; t-SNE resalta "
        "vecindarios locales. Los colores permiten seguir los mismos perfiles entre métodos."
    )
    st.dataframe(
        tsne_df.nlargest(20, "distancia_pca")[[
            "departamento", "provincia", "distrito", "perfil_riesgo",
            "PC1", "PC2", "TSNE1", "TSNE2", "distancia_pca",
        ]],
        hide_index=True,
        use_container_width=True,
    )
else:
    st.subheader("Conclusiones calculadas para la selección")
    high = agg.nlargest(10, "tasa_denuncias_100k")
    gaps = agg[agg["perfil_riesgo"].str.startswith("Crítico")].nlargest(10, "score_brecha_operativa")
    top_variables = loadings.assign(
        importancia=np.sqrt(loadings["PC1"] ** 2 + loadings["PC2"] ** 2)
    ).nlargest(5, "importancia")
    st.write(
        "Los distritos con mayor tasa anualizada son **"
        + ", ".join(high["distrito"].head(5)) + "**."
    )
    st.write(
        f"Se identificaron **{len(gaps):,} casos críticos entre los diez más prioritarios**; "
        "combinan incidencia superior a la mediana y cobertura policial inferior a la mediana."
    )
    st.write(
        "Las variables con mayor contribución conjunta a PC1–PC2 son **"
        + ", ".join(top_variables["variable"]) + "**."
    )
    counts = agg["perfil_riesgo"].value_counts()
    st.write("Distribución de perfiles: " + "; ".join(f"{name}: {count}" for name, count in counts.items()) + ".")
    st.subheader("Territorios con posible brecha")
    st.dataframe(
        gaps[[
            "departamento", "provincia", "distrito", "score_brecha_operativa",
            "tasa_denuncias_100k", "policias_por_100k_ref_2025",
            "comisarias_por_100k_ref_2020", "denuncias",
        ]],
        hide_index=True,
        use_container_width=True,
    )
