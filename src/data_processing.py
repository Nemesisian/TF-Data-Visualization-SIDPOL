from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

LEVEL = "PRINCIPALES_TIPOS"
ID_COLS = ["ubigeo", "departamento", "provincia", "distrito"]
CAPACITY_COLS = [
    "poblacion",
    "n_policias_ref_2025",
    "policias_por_100k_ref_2025",
    "n_comisarias_ref_2020",
    "comisarias_por_100k_ref_2020",
    "score_completitud",
    "latitud_promedio_comisaria_ref_2020",
    "longitud_promedio_comisaria_ref_2020",
]


def read_sidpol(path: str) -> pd.DataFrame:
    """Carga únicamente las columnas utilizadas por la aplicación."""
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    desired = ["anio", "mes", "fecha", "tipo_analisis", "tipo", "cantidad", *ID_COLS, *CAPACITY_COLS]
    usecols = [column for column in desired if column in header]
    required = {"anio", "mes", "tipo_analisis", "tipo", "cantidad", *ID_COLS}
    missing = required.difference(usecols)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {sorted(missing)}")

    df = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig", low_memory=False)
    df["anio"] = pd.to_numeric(df["anio"], errors="coerce").astype("Int64")
    df["mes"] = pd.to_numeric(df["mes"], errors="coerce").astype("Int64")
    df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0)
    if "fecha" in df:
        df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    else:
        df["fecha"] = pd.to_datetime(
            {"year": df["anio"], "month": df["mes"], "day": 1}, errors="coerce"
        )
    return df


def principal_types(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona el nivel aditivo que evita mezclar tipos y modalidades."""
    if LEVEL not in set(df["tipo_analisis"].dropna().astype(str)):
        raise ValueError(f"No se encontró el nivel aditivo requerido: {LEVEL}.")
    return df[df["tipo_analisis"].eq(LEVEL)].copy()


def apply_filters(
    df: pd.DataFrame,
    years,
    tipos=None,
    departamento="Todos",
    provincia="Todas",
    distrito="Todos",
) -> pd.DataFrame:
    out = df[df["anio"].isin(list(years))]
    if tipos:
        out = out[out["tipo"].isin(list(tipos))]
    if departamento != "Todos":
        out = out[out["departamento"].eq(departamento)]
    if provincia != "Todas":
        out = out[out["provincia"].eq(provincia)]
    if distrito != "Todos":
        out = out[out["distrito"].eq(distrito)]
    return out


def _safe_feature_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:55]


def aggregate_districts(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Produce una fila por distrito para el período seleccionado."""
    base = principal_types(df)
    if base.empty:
        return pd.DataFrame(), []

    totals = (
        base.groupby(ID_COLS, dropna=False, as_index=False)["cantidad"]
        .sum()
        .rename(columns={"cantidad": "denuncias"})
    )
    meta_cols = [column for column in CAPACITY_COLS if column in base]
    meta = base.groupby(ID_COLS, dropna=False, as_index=False)[meta_cols].median(numeric_only=True)
    out = totals.merge(meta, on=ID_COLS, how="left")

    months = max(1, base[["anio", "mes"]].drop_duplicates().shape[0])
    annualization = 12 / months
    population = out.get("poblacion", pd.Series(np.nan, index=out.index))
    police = out.get("n_policias_ref_2025", pd.Series(np.nan, index=out.index))
    stations = out.get("n_comisarias_ref_2020", pd.Series(np.nan, index=out.index))
    out["tasa_denuncias_100k"] = np.where(
        population > 0, out["denuncias"] / population * 100_000 * annualization, np.nan
    )
    out["denuncias_por_policia_ref_2025"] = np.where(
        police > 0, out["denuncias"] / police * annualization, np.nan
    )
    out["denuncias_por_comisaria_ref_2020"] = np.where(
        stations > 0, out["denuncias"] / stations * annualization, np.nan
    )

    types = base.pivot_table(index=ID_COLS, columns="tipo", values="cantidad", aggfunc="sum", fill_value=0)
    types = types.div(types.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    types.columns = [f"prop_{_safe_feature_name(column)}" for column in types.columns]
    prop_cols = types.columns.tolist()
    out = out.merge(types.reset_index(), on=ID_COLS, how="left")
    return out.replace([np.inf, -np.inf], np.nan), prop_cols


def add_profiles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rate = out["tasa_denuncias_100k"]
    police = out.get("policias_por_100k_ref_2025", pd.Series(np.nan, index=out.index))
    rate_median, police_median = rate.median(), police.median()
    if len(out) >= 3:
        out["nivel_criminalidad"] = pd.qcut(
            rate.rank(method="first"), 3, labels=["Baja", "Media", "Alta"]
        )
    else:
        out["nivel_criminalidad"] = "Media"
    out["perfil_riesgo"] = np.select(
        [
            (rate >= rate_median) & (police < police_median),
            (rate >= rate_median) & (police >= police_median),
            (rate < rate_median) & (police < police_median),
        ],
        [
            "Crítico: alta incidencia y baja capacidad",
            "Alta incidencia y alta capacidad",
            "Baja incidencia y baja capacidad",
        ],
        default="Baja incidencia y alta capacidad",
    )
    # Escala relativa 0–100 para priorizar incidencia alta y cobertura baja.
    incidence_rank = rate.rank(pct=True).fillna(0)
    coverage_rank = police.rank(pct=True).fillna(0)
    out["score_brecha_operativa"] = (100 * (0.65 * incidence_rank + 0.35 * (1 - coverage_rank))).round(2)
    return out


def descriptive_tables(df: pd.DataFrame):
    """Agregados ligeros utilizados por el dashboard principal."""
    base = principal_types(df)
    monthly = base.groupby(["fecha", "tipo"], as_index=False)["cantidad"].sum()
    ranking = base.groupby("tipo", as_index=False)["cantidad"].sum().sort_values("cantidad")
    return monthly, ranking
