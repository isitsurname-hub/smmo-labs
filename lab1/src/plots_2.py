"""Блок 2. Смешанная корреляционная матрица.

  num×num   -> |Pearson|
  cat×num   -> eta (корреляционное отношение)
  cat×cat   -> Cramér's V
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from plots_utils import _save, correlation_ratio, cramers_v


def _build_matrix(df, cfg):
    cols = cfg["num_ord_features"] + cfg["categorical_features"] + [cfg["target"]]
    n = len(cols)
    M = np.eye(n)
    numeric_like = set(cfg["num_ord_features"]) | {cfg["target"]}

    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = cols[i], cols[j]
            i_num, j_num = ci in numeric_like, cj in numeric_like

            if i_num and j_num:
                v = abs(df[ci].corr(df[cj]))
            elif i_num and not j_num:
                v = correlation_ratio(df[cj], df[ci])
            elif not i_num and j_num:
                v = correlation_ratio(df[ci], df[cj])
            else:
                v = cramers_v(df[ci], df[cj])

            v = 0.0 if np.isnan(v) else v
            M[i, j] = M[j, i] = v

    return pd.DataFrame(M, index=cols, columns=cols)


def plot_mixed_correlation(df, cfg):
    Mdf = _build_matrix(df, cfg)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(Mdf, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                square=True, cbar_kws={"label": "сила связи [0..1]"}, ax=ax)
    ax.set_title("Смешанная корреляционная матрица\n"
                 "(num×num=|Pearson|,  cat×num=eta,  cat×cat=Cramér's V)")
    _save(fig, "2_mixed_correlation.png", cfg)
    return Mdf