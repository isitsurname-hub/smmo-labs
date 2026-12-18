"""Блок 1. Цель vs каждый признак.

  1a — scatter + линия тренда для числовых и ordinal
  1b — boxplot + strip для категориальных

Каждый признак — отдельная PNG.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from plots_utils import _save


def _plot_numeric(df, feat, target, cfg):
    fig, ax = plt.subplots(figsize=(7, 5))
    sub = df[[feat, target]].dropna()

    ax.scatter(sub[feat], sub[target], alpha=0.35, s=15, edgecolor="none")

    if len(sub) > 1 and sub[feat].nunique() > 1:
        k, b = np.polyfit(sub[feat], sub[target], 1)
        xs = np.linspace(sub[feat].min(), sub[feat].max(), 100)
        ax.plot(xs, k * xs + b, color="red", lw=2)
        r = sub[feat].corr(sub[target])
        ax.set_title(f"{feat} vs {target}   |  Pearson r = {r:.3f}")
    else:
        ax.set_title(f"{feat} vs {target}")

    ax.set_xlabel(feat)
    ax.set_ylabel(target)
    _save(fig, f"1a_{feat}_vs_{target}.png", cfg)


def _plot_categorical(df, feat, target, cfg):
    fig, ax = plt.subplots(figsize=(7, 5))
    order = df.groupby(feat)[target].median().sort_values().index.tolist()

    sns.boxplot(data=df, x=feat, y=target, order=order,
                ax=ax, showfliers=False, palette="Set2")
    sns.stripplot(data=df, x=feat, y=target, order=order,
                  ax=ax, color="black", alpha=0.3, size=2)

    counts = df[feat].value_counts().reindex(order).to_dict()
    ax.set_title(f"{target} by {feat}\ncounts: {counts}")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, f"1b_{feat}_vs_{target}.png", cfg)


def plot_target_vs_features(df, cfg):
    """Строит все графики Блока 1."""
    target = cfg["target"]

    for feat in cfg["num_ord_features"]:
        _plot_numeric(df, feat, target, cfg)

    for feat in cfg["categorical_features"]:
        _plot_categorical(df, feat, target, cfg)    