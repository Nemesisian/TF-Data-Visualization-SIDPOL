import plotly.express as px

PALETTE = px.colors.qualitative.Safe


def variance_chart(variance):
    fig = px.bar(variance, x="componente", y="varianza", title="Varianza explicada por componente")
    fig.add_scatter(x=variance.componente, y=variance.acumulada, name="Acumulada", mode="lines+markers", yaxis="y2")
    fig.update_layout(yaxis_tickformat=".0%", yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05]))
    return fig


def scatter(df, x, y, color, title):
    hover = {c: True for c in ["departamento", "provincia", "distrito", "denuncias", "tasa_denuncias_100k", "policias_por_100k_ref_2025", "comisarias_por_100k_ref_2020"] if c in df}
    return px.scatter(df, x=x, y=y, color=color, hover_name="distrito", hover_data=hover, color_discrete_sequence=PALETTE, title=title, opacity=.78)
