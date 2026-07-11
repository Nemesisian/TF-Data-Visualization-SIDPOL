from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = [
    "tasa_denuncias_100k", "policias_por_100k_ref_2025", "comisarias_por_100k_ref_2020",
    "denuncias_por_policia_ref_2025", "denuncias_por_comisaria_ref_2020",
    "n_policias_ref_2025", "n_comisarias_ref_2020", "poblacion", "score_completitud",
]


def prepare_matrix(df: pd.DataFrame, prop_cols: list[str]):
    features = [c for c in [*BASE_FEATURES, *prop_cols] if c in df and df[c].notna().any() and df[c].nunique(dropna=True) > 1]
    x = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(x), columns=features, index=df.index)
    log_cols = []
    for c in features:
        if not c.startswith("prop_") and x[c].min() >= 0 and abs(x[c].skew()) > 1:
            x[c] = np.log1p(x[c]); log_cols.append(c)
    scaled = StandardScaler().fit_transform(x)
    return scaled, features, log_cols


def run_pca(df: pd.DataFrame, prop_cols: list[str]):
    x, features, logs = prepare_matrix(df, prop_cols)
    if len(df) < 3: raise ValueError("Se necesitan al menos 3 distritos para PCA.")
    model = PCA(n_components=min(len(features), len(df)))
    z = model.fit_transform(x)
    result = df.copy(); result["PC1"] = z[:, 0]; result["PC2"] = z[:, 1]
    result["distancia_pca"] = np.sqrt(result.PC1 ** 2 + result.PC2 ** 2)
    loadings = pd.DataFrame(model.components_[:2].T, index=features, columns=["PC1", "PC2"]).reset_index(names="variable")
    variance = pd.DataFrame({"componente": [f"PC{i+1}" for i in range(len(model.explained_variance_ratio_))], "varianza": model.explained_variance_ratio_})
    variance["acumulada"] = variance["varianza"].cumsum()
    return result, loadings, variance, features, logs, x


def run_tsne(df: pd.DataFrame, x, perplexity=30, random_state=42):
    if len(df) < 4: raise ValueError("Se necesitan al menos 4 distritos para t-SNE.")
    safe = max(2, min(float(perplexity), len(df) - 1))
    z = TSNE(n_components=2, perplexity=safe, random_state=random_state, init="pca", learning_rate="auto", max_iter=1000).fit_transform(x)
    out = df.copy(); out["TSNE1"] = z[:, 0]; out["TSNE2"] = z[:, 1]
    return out, safe
