from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

BLUE = "#4E79A7"
ORANGE = "#F28E2B"
RED = "#E15759"
TEAL = "#76B7B2"
GREEN = "#59A14F"
YELLOW = "#EDC948"
PALETTE = [BLUE, ORANGE, RED, TEAL, GREEN, YELLOW, "#B07AA1", "#FF9DA7"]
RISK_COLORS = {
    "Crítico: alta incidencia y baja capacidad": RED,
    "Alta incidencia y alta capacidad": BLUE,
    "Baja incidencia y baja capacidad": ORANGE,
    "Baja incidencia y alta capacidad": TEAL,
}


def style_figure(fig, height=390, legend=True, margins=None):
    fig.update_layout(template="plotly_white")
    margins = margins or dict(l=55, r=25, t=70, b=70)
    fig.update_layout(
        height=height,
        margin=margins,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", color="#334155"),
        title=dict(font=dict(size=19, color="#26364A"), x=0.01, xanchor="left", y=0.98),
        legend=dict(
            orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0,
            font=dict(size=10), title_text="",
        ),
        showlegend=legend,
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(gridcolor="#E9EDF2", zeroline=False)
    fig.update_yaxes(gridcolor="#E9EDF2", zeroline=False)
    return fig


def monthly_chart(monthly):
    fig = px.line(
        monthly,
        x="fecha",
        y="cantidad",
        color="tipo",
        color_discrete_sequence=PALETTE,
        labels={"fecha": "Fecha", "cantidad": "Total denuncias", "tipo": "Tipo"},
        title="Evolución mensual",
    )
    fig.update_traces(mode="lines", line_width=2.4, hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra>%{fullData.name}</extra>")
    return style_figure(fig, 465, margins=dict(l=65, r=25, t=65, b=120))


def ranking_chart(ranking):
    ranking = ranking.copy()
    ranking["tipo_etiqueta"] = ranking["tipo"].str.replace(
        "DELITOS CONTRA LA ", "DELITOS CONTRA LA<br>", regex=False
    )
    fig = px.bar(
        ranking,
        x="cantidad",
        y="tipo_etiqueta",
        orientation="h",
        color_discrete_sequence=[BLUE],
        text_auto=",.0f",
        labels={"cantidad": "Total denuncias", "tipo_etiqueta": ""},
        title="Ranking de tipos de delito",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickfont=dict(size=10), automargin=True)
    return style_figure(fig, 465, legend=False, margins=dict(l=210, r=45, t=65, b=65))


def territory_map(df):
    plot = df.dropna(subset=["latitud_promedio_comisaria_ref_2020", "longitud_promedio_comisaria_ref_2020"])
    fig = px.scatter_map(
        plot,
        lat="latitud_promedio_comisaria_ref_2020",
        lon="longitud_promedio_comisaria_ref_2020",
        size="denuncias",
        color="perfil_riesgo",
        color_discrete_map=RISK_COLORS,
        hover_name="distrito",
        hover_data={
            "departamento": True,
            "denuncias": ":,.0f",
            "tasa_denuncias_100k": ":,.1f",
            "policias_por_100k_ref_2025": ":,.1f",
            "latitud_promedio_comisaria_ref_2020": False,
            "longitud_promedio_comisaria_ref_2020": False,
        },
        zoom=4.1,
        center={"lat": -9.2, "lon": -75.1},
        size_max=25,
        title="Mapa territorial de incidencia y brecha operativa",
    )
    fig.update_layout(map_style="carto-positron")
    return style_figure(fig, 510, margins=dict(l=25, r=25, t=65, b=105))


def capacity_scatter(df):
    fig = px.scatter(
        df,
        x="policias_por_100k_ref_2025",
        y="tasa_denuncias_100k",
        size="denuncias",
        color="perfil_riesgo",
        color_discrete_map=RISK_COLORS,
        hover_name="distrito",
        hover_data={"departamento": True, "comisarias_por_100k_ref_2020": ":,.1f"},
        labels={
            "policias_por_100k_ref_2025": "Policías por 100 mil (referencia 2025)",
            "tasa_denuncias_100k": "Tasa anualizada de denuncias por 100 mil",
            "perfil_riesgo": "Segmento",
        },
        title="Relación entre incidencia delictiva y capacidad policial",
        opacity=0.75,
    )
    return style_figure(fig, 510, margins=dict(l=80, r=25, t=65, b=105))


def gap_chart(df):
    top = df.nlargest(10, "score_brecha_operativa").sort_values("score_brecha_operativa")
    fig = px.bar(
        top,
        x="score_brecha_operativa",
        y="distrito",
        orientation="h",
        color="perfil_riesgo",
        color_discrete_map=RISK_COLORS,
        text="score_brecha_operativa",
        labels={"score_brecha_operativa": "Score de brecha operativa", "distrito": ""},
        title="Top 10 distritos con mayor brecha operativa",
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    return style_figure(fig, 430, legend=False, margins=dict(l=180, r=55, t=65, b=65))


def variance_chart(variance):
    fig = go.Figure()
    fig.add_bar(x=variance["componente"], y=variance["varianza"], name="Individual", marker_color=BLUE)
    fig.add_scatter(
        x=variance["componente"], y=variance["acumulada"], name="Acumulada", mode="lines+markers",
        yaxis="y2", line_color=ORANGE,
    )
    fig.update_layout(
        title="Varianza explicada por componente",
        yaxis_tickformat=".0%",
        yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05]),
    )
    return style_figure(fig, 430)


def scatter(df, x, y, color, title):
    hover = {
        column: True
        for column in [
            "departamento", "provincia", "distrito", "denuncias", "tasa_denuncias_100k",
            "policias_por_100k_ref_2025", "comisarias_por_100k_ref_2020",
        ]
        if column in df
    }
    color_map = RISK_COLORS if color == "perfil_riesgo" else None
    fig = px.scatter(
        df, x=x, y=y, color=color, hover_name="distrito", hover_data=hover,
        color_discrete_sequence=PALETTE, color_discrete_map=color_map, title=title, opacity=0.78,
    )
    return style_figure(fig, 520)
