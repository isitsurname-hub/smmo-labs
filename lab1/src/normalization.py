"""Нормализация и стандартизация числовых признаков.

Встраивается в конвейер: берёт DataFrame, применяет выбранный метод
к cfg["num_ord_features"], сохраняет результат в
data/feature_matrix_normalized.csv и возвращает преобразованный DataFrame.

CLI:
    python main.py normalize          — стандартизация (Z-score)
    python main.py normalize minmax   — минимаксная нормализация
    python main.py normalize robust   — робастная нормализация
    python main.py normalize maxabs   — масштабирование по |max|
"""
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
)

from plots_utils import _save


# ============================================================
# Выбор scaler'а
# ============================================================
def _get_scaler(method: str):
    """Возвращает экземпляр scaler по имени метода."""
    scalers = {
        "standard": StandardScaler(),
        "minmax":   MinMaxScaler(),
        "robust":   RobustScaler(),
        "maxabs":   MaxAbsScaler(),
    }
    if method not in scalers:
        raise ValueError(
            f"Неизвестный метод нормализации: '{method}'. "
            f"Доступны: {list(scalers.keys())}"
        )
    return scalers[method]


# ============================================================
# Основная функция
# ============================================================
def normalize_features(df, cfg, method="standard"):
    """Нормализует числовые признаки и возвращает новый DataFrame.

    Категориальные и целевая переменная остаются нетронутыми.
    """
    df_out = df.copy()
    feats = cfg["num_ord_features"]

    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise KeyError(f"Нет признаков в DataFrame: {missing}")

    X = df[feats].astype(float).values
    scaler = _get_scaler(method)
    X_scaled = scaler.fit_transform(X)

    for i, feat in enumerate(feats):
        df_out[feat] = X_scaled[:, i]

    print(f"  Признаки: {feats}")
    print(f"  mean до:    {df[feats].astype(float).mean().round(4).to_numpy()}")
    print(f"  mean после: {df_out[feats].mean().round(4).to_numpy()}")
    print(f"  std  после: {df_out[feats].std(ddof=0).round(4).to_numpy()}")

    return df_out


# ============================================================
# График сравнения распределений
# ============================================================
def plot_normalization_comparison(df_orig, df_norm, cfg, method):
    """Строит сетку распределений «до / после» по каждому признаку."""
    feats = cfg["num_ord_features"]
    n = len(feats)

    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 6))
    fig.suptitle(f"Нормализация ({method}): распределения до/после",
                 fontsize=14, y=1.02)

    for j, feat in enumerate(feats):
        axes[0, j].hist(df_orig[feat].dropna(), bins=30,
                        color="steelblue", alpha=0.85, edgecolor="white")
        axes[0, j].set_title(f"{feat}\n(до)", fontsize=9)
        axes[0, j].tick_params(labelsize=7)

        axes[1, j].hist(df_norm[feat].dropna(), bins=30,
                        color="darkorange", alpha=0.85, edgecolor="white")
        axes[1, j].set_title(f"{feat}\n(после)", fontsize=9)
        axes[1, j].tick_params(labelsize=7)

    fig.tight_layout()
    _save(fig, f"normalization_{method}_comparison.png", cfg)
    plt.close(fig)


# ============================================================
# Полный цикл (вход из main.py)
# ============================================================
def run_normalization(df, cfg, method=None):
    """Нормализует признаки, сохраняет CSV, строит сравнение.

    Возвращает нормализованный DataFrame.
    """
    if method is None:
        method = cfg["normalization_method"]

    print(f">>> Нормализация методом: {method}")
    df_norm = normalize_features(df, cfg, method=method)

    path = cfg["normalized_csv"]
    df_norm.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  Сохранено: {path}")

    plot_normalization_comparison(df, df_norm, cfg, method)
    return df_norm
