"""Анализ целевой функции price_rub.

Строит две гистограммы:
  target_hist.png      — распределение price_rub
  target_log_hist.png  — распределение log(price_rub)

Обе сохраняются в output/target/.

Для более гладкого вида и сходства с нормальным распределением:
  * число бинов уменьшено (20 вместо 40);
  * KDE-кривая сглажена (bw_adjust=1.5).
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from plots_utils import _save


def _hist(series, title, xlabel, filename, cfg, bins=20):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        series,
        kde=True,
        ax=ax,
        color="steelblue",
        bins=bins,
        kde_kws={"bw_adjust": 1.5},   # сглаживаем KDE
    )

    ax.axvline(series.mean(),   color="red",   ls="--", lw=1.5,
               label=f"mean = {series.mean():.2f}")
    ax.axvline(series.median(), color="green", ls="--", lw=1.5,
               label=f"median = {series.median():.2f}")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.legend()

    _save(fig, filename, cfg, subdir="target")


def analyze_target(df, cfg):
    """Строит гистограммы для цены и её логарифма."""
    series = df[cfg["target"]].dropna()
    print(f"Целевая: {series.shape[0]} наблюдений, "
          f"min={series.min():.0f}, max={series.max():.0f}")

    # --- 1. Гистограмма сырой цены (20 бинов — гладко) ---
    _hist(series,
          title="Распределение price_rub",
          xlabel="price_rub",
          filename="target_hist.png",
          cfg=cfg,
          bins=20)

    # --- 2. Гистограмма логарифма (20 бинов — гладко) ---
    if (series > 0).all():
        log_series = np.log(series)
        _hist(log_series,
              title="Распределение log(price_rub)",
              xlabel="log(price_rub)",
              filename="target_log_hist.png",
              cfg=cfg,
              bins=20)
    else:
        print("! есть значения <= 0, логарифм пропущен")