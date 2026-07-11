from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL = "PRINCIPALES_TIPOS"
ID_COLS = ["ubigeo", "departamento", "provincia", "distrito"]
CAPACITY_COLS = [
    "poblacion", "n_policias_ref_2025", "policias_por_100k_ref_2025",
    "n_comisarias_ref_2020", "comisarias_por_100k_ref_2020", "score_completitud",
]


def read_sidpol(path: str) -> pd.DataFrame:
    """Lee solo columnas reales necesarias, normalizando tipos sin inventar campos."""
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    desired = ["anio", "mes", "tipo_analisis", "tipo", "cantidad", *ID_COLS, *CAPACITY_COLS]
    usecols = [c for c in desired if c in header]
    required = {"anio", "tipo_analisis", "tipo", "cantidad", *ID_COLS}
    missing = required.difference(usecols)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {sorted(missing)}")
    df = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig", low_memory=False)
    df["anio"] = pd.to_numeric(df["anio"], errors="coerce").astype("Int64")
    df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0)
    return df


def available_level(df: pd.DataFrame) -> str:
    levels = df["tipo_analisis"].dropna().astype(str).unique()
    if LEVEL in levels:
        return LEVEL
    candidates = [x for x in levels if "TIPO" in x.upper() and "MODAL" not in x.upper()]
    if candidates:
        return candidates[0]
    raise ValueError("No se encontró un nivel de tipos que evite duplicar denuncias.")


def apply_filters(df: pd.DataFrame, years, departamento="Todos", provincia="Todas", distrito="Todos"):
    out = df[df["anio"].isin(list(years))]
    if departamento != "Todos": out = out[out["departamento"] == departamento]
    if provincia != "Todas": out = out[out["provincia"] == provincia]
    if distrito != "Todos": out = out[out["distrito"] == distrito]
    return out


def aggregate_districts(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Una fila por distrito para el período; suma solo PRINCIPALES_TIPOS."""
    level = available_level(df)
    base = df[df["tipo_analisis"].eq(level)].copy()
    if base.empty: return pd.DataFrame(), []
    totals = base.groupby(ID_COLS, dropna=False, as_index=False)["cantidad"].sum().rename(columns={"cantidad": "denuncias"})
    meta_cols = [c for c in CAPACITY_COLS if c in base]
    meta = base.groupby(ID_COLS, dropna=False, as_index=False)[meta_cols].median(numeric_only=True)
    out = totals.merge(meta, on=ID_COLS, how="left")
    years = max(1, base["anio"].nunique())
    out["tasa_denuncias_100k"] = np.where(out["poblacion"] > 0, out["denuncias"] / out["poblacion"] * 100000 / years, np.nan)
    out["denuncias_por_policia_ref_2025"] = np.where(out.get("n_policias_ref_2025", 0) > 0, out["denuncias"] / out["n_policias_ref_2025"] / years, np.nan)
    out["denuncias_por_comisaria_ref_2020"] = np.where(out.get("n_comisarias_ref_2020", 0) > 0, out["denuncias"] / out["n_comisarias_ref_2020"] / years, np.nan)
    types = base.pivot_table(index=ID_COLS, columns="tipo", values="cantidad", aggfunc="sum", fill_value=0)
    types = types.div(types.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    types.columns = [f"prop_{str(c).lower().replace(' ', '_')[:45]}" for c in types.columns]
    prop_cols = types.columns.tolist()
    out = out.merge(types.reset_index(), on=ID_COLS, how="left")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out, prop_cols


def add_profiles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rate = out["tasa_denuncias_100k"]
    police = out.get("policias_por_100k_ref_2025", pd.Series(np.nan, index=out.index))
    rq, pq = rate.median(), police.median()
    out["nivel_criminalidad"] = pd.qcut(rate.rank(method="first"), 3, labels=["Baja", "Media", "Alta"])
    out["perfil_riesgo"] = np.select(
        [(rate >= rq) & (police < pq), (rate >= rq) & (police >= pq), (rate < rq) & (police < pq)],
        ["Brecha de cobertura", "Alta incidencia / alta cobertura", "Baja incidencia / baja cobertura"],
        default="Baja incidencia / alta cobertura",
    )
    return out
