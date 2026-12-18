"""Подготовка общего регрессионного эксперимента для обеих лабораторных."""
import numpy as np
import pandas as pd

from config import CONFIG
from data_io import load_processed
from matrix_visualization import build_matrices
from normalization import normalize_features


CURVED_FACTORS = tuple(CONFIG["numeric_features"])


def add_quadratic_terms(design):
    """Расширяет линейную матрицу квадратами количественных факторов."""
    squares = design.loc[:, list(CURVED_FACTORS)].pow(2).add_suffix("_sq")
    return pd.concat([design, squares], axis=1)


def fit_experiment():
    raw = load_processed()
    prepared = raw.copy()
    # Один Windows 10 давал индикатор единичного наблюдения и рычаг 1.
    prepared["os"] = prepared["os"].replace({"Windows 10": "Windows", "Windows 11": "Windows"})
    normalized = normalize_features(prepared, CONFIG, CONFIG["normalization_method"])
    levels, planning, results = build_matrices(normalized, CONFIG)
    planning = add_quadratic_terms(planning)
    design = planning.set_index("id").assign(intercept=1.0)
    design = design[["intercept", *planning.columns.drop("id")]]
    prices = results.set_index("id")[CONFIG["target"]].map(np.asarray)
    valid = np.isfinite(design).all(axis=1) & prices.map(
        lambda values: bool(np.all(np.isfinite(values) & (values > 0)))
    )
    x = design.loc[valid]
    samples = prices.loc[valid]
    counts = samples.map(len).to_numpy()
    means = samples.map(np.mean).to_numpy()
    a = x.to_numpy()
    weighted_a = a * np.sqrt(counts)[:, None]
    weighted_y = means * np.sqrt(counts)
    beta, _, rank, _ = np.linalg.lstsq(weighted_a, weighted_y, rcond=None)
    if rank != a.shape[1]:
        raise ValueError(f"Ранг матрицы {rank}, ожидается {a.shape[1]}")
    return raw, levels, planning, results, x, samples, counts, means, beta
