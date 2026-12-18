"""Блок 3. Зависимости МЕЖДУ числовыми признаками.

Для каждой пары (i, j) числовых/ordinal признаков — отдельный scatter
с линией тренда и подписанным коэффициентом Пирсона.

Итого: C(N,2) картинок, N = len(cfg['num_ord_features']).
"""
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt

from plots_utils import _save


def _plot_pair(df, f1, f2, cfg):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sub = df[[f1, f2]].dropna()

    ax.scatter(sub[f1], sub[f2], alpha=0.35, s=15, edgecolor="none")

    if len(sub) > 1 and sub[f1].nunique() > 1:
        k, b = np.polyfit(sub[f1], sub[f2], 1)
        xs = np.linspace(sub[f1].min(), sub[f1].max(), 100)
        ax.plot(xs, k * xs + b, color="red", lw=2)

    r = sub[f1].corr(sub[f2])
    ax.set_title(f"{f2} vs {f1}   |  Pearson r = {r:.3f}")
    ax.set_xlabel(f1)
    ax.set_ylabel(f2)

    _save(fig, f"3_{f1}__{f2}.png", cfg)


def plot_num_num_all(df, cfg):
    """Строит scatter для каждой пары числовых признаков."""
    feats = cfg["num_ord_features"]
    for f1, f2 in combinations(feats, 2):
        _plot_pair(df, f1, f2, cfg)