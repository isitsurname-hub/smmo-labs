"""Общие утилиты для plots_*: сохранение и меры связи."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency


def _save(fig, filename, cfg, subdir=None):
    """Сохраняет фигуру в output/<subdir> или output/figures/, затем закрывает.

    subdir=None  -> output_dir (figures)
    subdir='target' -> output_target_dir
    """
    if cfg["save_figures"]:
        base = cfg["output_dir"]
        if subdir == "target":
            base = cfg["output_target_dir"]
        base.mkdir(parents=True, exist_ok=True)
        path = base / filename
        fig.savefig(path, dpi=cfg["dpi"])
        print("Saved figure:", path)
    plt.close(fig)


def correlation_ratio(cat, num):
    """eta in [0,1] — сила связи категориального и числового."""
    sub = pd.DataFrame({"c": cat, "n": num}).dropna()
    if sub.empty:
        return 0.0
    grand = sub["n"].mean()
    ss_between = sub.groupby("c")["n"].apply(
        lambda g: len(g) * (g.mean() - grand) ** 2).sum()
    ss_total = ((sub["n"] - grand) ** 2).sum()
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0


def cramers_v(cat1, cat2):
    """V Крамера с bias-correction, [0,1]."""
    sub = pd.DataFrame({"a": cat1, "b": cat2}).dropna()
    if sub.empty:
        return 0.0
    ct = pd.crosstab(sub["a"], sub["b"])
    if ct.values.sum() == 0:
        return 0.0
    chi2, _, _, _ = chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    r, k = ct.shape
    phi2     = chi2 / n
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr    = r - (r - 1) ** 2 / (n - 1)
    kcorr    = k - (k - 1) ** 2 / (n - 1)
    denom    = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0