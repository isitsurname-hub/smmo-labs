"""Линейная регрессия для предсказания price_rub.

Данные читаются из готовых матриц:
  output/target/matrix_planning.csv  — X (уникальные комбинации признаков)
  output/target/matrix_results.csv   — Y, где для каждого id лежит
                                       JSON-список цен
  output/target/matrix_levels.csv    — исходные признаки для диагностики

Список цен агрегируется в медиану, обучение идёт на уникальных комбинациях.

Обучаем две модели:
  * target = price_rub        (сырая медианная цена)
  * target = log(price_rub)   (лог) -- основная

Для лог-модели при обратном преобразовании применяется ПОПРАВКА СМЭШИНГА
(Duan's smearing estimator):
    y_rub = exp(y_log_pred) * S,   где S = mean(exp(residuals_log_train))
Это компенсирует систематическое занижение при exp(log(median)),
вызванное неравенством Йенсена.

Для каждой модели: метрики train/test, 5-fold CV, диагностика остатков,
стандартизованные коэффициенты. Для лог-модели — полный OLS-отчёт.

Все артефакты сохраняются в output/target/.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats

from plots_utils import _save
import matrix_visualization


# ============================================================
# Метрики
# ============================================================
def _metrics(y_true, y_pred):
    return {
        "R2":   float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE":  float(mean_absolute_error(y_true, y_pred)),
    }


# ============================================================
# Обучение одной модели
# ============================================================
def _train_one(X, y, cfg, label, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression().fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")

    residuals = pd.Series(
        np.asarray(y_test) - np.asarray(y_pred_test),
        index=X_test.index,
    )

    return {
        "label": label,
        "model": model,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred_train": y_pred_train, "y_pred_test": y_pred_test,
        "metrics": {
            "train": _metrics(y_train, y_pred_train),
            "test":  _metrics(y_test,  y_pred_test),
        },
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std":  float(cv_r2.std()),
        "test_idx":   X_test.index,
        "residuals":  residuals,
    }


# ============================================================
# Смэшинг-фактор (Duan's smearing estimator)
# ============================================================
def _smearing_factor(res):
    """Считает S = mean(exp(residuals_log_train)).

    Используется при обратном преобразовании лог-модели:
        y_rub = exp(y_log_pred) * S

    Компенсирует систематическое занижение (неравенство Йенсена).
    """
    residuals_train = np.asarray(res["y_train"]) - np.asarray(res["y_pred_train"])
    return float(np.mean(np.exp(residuals_train)))


# ============================================================
# predicted vs actual
# ============================================================
def _plot_pred_vs_actual(res, cfg, filename, log_scale=False, smearing_factor=1.0):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    y_true = np.asarray(res["y_test"]).copy()
    y_pred = np.asarray(res["y_pred_test"]).copy()
    if log_scale:
        y_true = np.exp(y_true)
        # применяем поправку Смэшинга к предсказаниям
        y_pred = np.exp(y_pred) * smearing_factor

    ax.scatter(y_true, y_pred, alpha=0.4, s=15, edgecolor="none")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="идеальное предсказание")

    title = f"{res['label']}: predicted vs actual (test)"
    if log_scale and smearing_factor != 1.0:
        title += f"\n(smearing factor S = {smearing_factor:.4f})"

    ax.set_xlabel("actual price_rub")
    ax.set_ylabel("predicted price_rub")
    ax.set_title(title)
    ax.legend()
    _save(fig, filename, cfg, subdir="target")


# ============================================================
# Диагностика остатков
# ============================================================
def _standardized_residuals(residuals):
    r = np.asarray(residuals, dtype=float)
    s = r.std(ddof=1)
    return r / s if s > 0 else r


def _plot_residuals(res, cfg, filename):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(res["y_pred_test"], res["residuals"],
               alpha=0.4, s=14, edgecolor="none", color="steelblue")
    ax.axhline(0, color="red", ls="--", lw=1.5)
    ax.set_xlabel("Fitted (predicted)")
    ax.set_ylabel("Residual")
    ax.set_title(f"{res['label']}: Residuals vs Fitted")
    _save(fig, filename, cfg, subdir="target")


def _plot_std_residuals(res, cfg, filename):
    std_r = _standardized_residuals(res["residuals"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(res["y_pred_test"], std_r,
               alpha=0.4, s=14, edgecolor="none", color="steelblue")
    ax.axhline(0,  color="red",  ls="--", lw=1.5)
    ax.axhline( 2, color="gray", ls=":",  lw=1.0)
    ax.axhline(-2, color="gray", ls=":",  lw=1.0)
    ax.set_xlabel("Fitted (predicted)")
    ax.set_ylabel("Standardized residual")
    ax.set_title(f"{res['label']}: Standardized Residuals vs Fitted\n"
                 f"(пунктиры = ±2σ)")
    _save(fig, filename, cfg, subdir="target")


def _plot_normal_probability(res, cfg, filename):
    std_r = _standardized_residuals(res["residuals"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    stats.probplot(std_r, dist="norm", plot=ax)
    ax.get_lines()[0].set_marker("o")
    ax.get_lines()[0].set_markerfacecolor("steelblue")
    ax.get_lines()[0].set_markeredgecolor("steelblue")
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[0].set_alpha(0.5)
    ax.get_lines()[1].set_color("red")
    ax.set_title(f"{res['label']}: Normal Probability Plot\n"
                 f"(standardized residuals)")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Sample quantiles")
    _save(fig, filename, cfg, subdir="target")


def _plot_residuals_by_feature(res, levels, cfg, filename):
    test_idx = res["test_idx"]
    resid    = res["residuals"]
    df_test  = levels.loc[test_idx]

    num_feats = cfg["num_ord_features"]
    cat_feats = cfg["categorical_features"]
    ncols     = max(len(num_feats), len(cat_feats))

    fig, axes = plt.subplots(2, ncols, figsize=(3.2 * ncols, 7.5))

    for j, feat in enumerate(num_feats):
        ax = axes[0, j]
        x  = df_test[feat].astype(float).values
        y  = resid.values

        ax.scatter(x, y, alpha=0.4, s=10, edgecolor="none", color="steelblue")
        ax.axhline(0, color="red", ls="--", lw=1.2)

        if len(x) > 1 and np.unique(x).size > 1:
            k, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, k * xs + b, color="darkorange", lw=1.5)

        ax.set_title(f"Residuals vs {feat}", fontsize=10)
        ax.set_xlabel(feat, fontsize=9)
        if j == 0:
            ax.set_ylabel("Residual")

    for j, feat in enumerate(cat_feats):
        ax = axes[1, j]
        plot_df = pd.DataFrame({
            feat:       df_test[feat].values,
            "residual": resid.values,
        })
        order = plot_df.groupby(feat)["residual"].median().sort_values().index.tolist()

        sns.boxplot(data=plot_df, x=feat, y="residual", order=order,
                    ax=ax, showfliers=False, palette="Set2")
        sns.stripplot(data=plot_df, x=feat, y="residual", order=order,
                      ax=ax, color="black", alpha=0.3, size=2)
        ax.axhline(0, color="red", ls="--", lw=1.2)

        ax.set_title(f"Residuals by {feat}", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        if j == 0:
            ax.set_ylabel("Residual")

    for j in range(len(num_feats), ncols):
        axes[0, j].axis("off")
    for j in range(len(cat_feats), ncols):
        axes[1, j].axis("off")

    fig.suptitle(f"{res['label']}: остатки от каждого признака (test set)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    _save(fig, filename, cfg, subdir="target")


# ============================================================
# Стандартизованные коэффициенты
# ============================================================
def _plot_coefficients(res, cfg, filename):
    X_train = res["X_train"]
    mu      = X_train.mean()
    sigma   = X_train.std(ddof=0).replace(0, 1)
    X_std   = (X_train - mu) / sigma

    model_std = LinearRegression().fit(X_std, res["y_train"])
    coefs = pd.Series(model_std.coef_, index=X_train.columns).sort_values()

    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(coefs))))
    colors = ["crimson" if v < 0 else "steelblue" for v in coefs]
    ax.barh(coefs.index, coefs.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("standardized coefficient")
    ax.set_title(f"{res['label']}: стандартизованные коэффициенты")
    _save(fig, filename, cfg, subdir="target")


# ============================================================
# Сохранение отчётов
# ============================================================
def _save_metrics_report(results, log_metrics_rub, smearing_factor, cfg):
    rows = []
    for res in results:
        rows.append({
            "model":      res["label"],
            "R2_train":   res["metrics"]["train"]["R2"],
            "R2_test":    res["metrics"]["test"]["R2"],
            "RMSE_train": res["metrics"]["train"]["RMSE"],
            "RMSE_test":  res["metrics"]["test"]["RMSE"],
            "MAE_train":  res["metrics"]["train"]["MAE"],
            "MAE_test":   res["metrics"]["test"]["MAE"],
            "CV_R2_mean": res["cv_r2_mean"],
            "CV_R2_std":  res["cv_r2_std"],
        })
    rows.append({
        "model":      f"target=log(price_rub), "
                      f"метрики в рублях (smearing S={smearing_factor:.4f})",
        "R2_train":   np.nan, "R2_test": log_metrics_rub["R2"],
        "RMSE_train": np.nan, "RMSE_test": log_metrics_rub["RMSE"],
        "MAE_train":  np.nan, "MAE_test":  log_metrics_rub["MAE"],
        "CV_R2_mean": np.nan, "CV_R2_std": np.nan,
    })
    df_out = pd.DataFrame(rows)
    path = cfg["output_target_dir"] / "regression_metrics.csv"
    df_out.to_csv(path, index=False, encoding="utf-8-sig")
    print("Saved metrics:", path)
    return df_out


def _save_coefficients(res, cfg, filename):
    model = res["model"]
    coefs = pd.Series(model.coef_, index=res["X_train"].columns, name="coefficient")
    coefs.loc["intercept"] = model.intercept_
    path = cfg["output_target_dir"] / filename
    coefs.to_csv(path, encoding="utf-8-sig", header=True)
    print("Saved coefficients:", path)
    return coefs


def _save_ols_summary(X, y, cfg, filename):
    X_const = sm.add_constant(X)
    ols = sm.OLS(y, X_const).fit()
    path = cfg["output_target_dir"] / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(ols.summary()))
    print("Saved OLS summary:", path)
    return ols


# ============================================================
# Точка входа
# ============================================================
def train_linear_regression(cfg, test_size=0.2, random_state=42):
    print("=" * 62)
    print("ЛИНЕЙНАЯ РЕГРЕССИЯ")
    print("  данные: matrix_planning.csv + matrix_results.csv")
    print("  X: уникальные комбинации признаков")
    print("  y: МЕДИАННАЯ цена по каждой уникальной комбинации")
    print("  лог-модель: обратное преобразование с поправкой Смэшинга")
    print("=" * 62)

    levels, X_df, Y_df = matrix_visualization.load_matrices(cfg)

    ids           = X_df["id"].values
    feature_names = [c for c in X_df.columns if c != "id"]

    X = X_df[feature_names].copy()
    X.index = ids

    levels_idx = levels.set_index("id")

    y_raw = np.array(
        [float(np.median(prices)) for prices in Y_df[cfg["target"]].tolist()],
        dtype=float,
    )

    mask = np.isfinite(X).all(axis=1).to_numpy() & np.isfinite(y_raw) & (y_raw > 0)
    if not mask.all():
        print(f"Исключено комбинаций с пропусками, бесконечностями "
              f"или неположительной ценой: {(~mask).sum()}")
        X = X.loc[mask]
        levels_idx = levels_idx.loc[X.index]
        y_raw = y_raw[mask]

    y_log = np.log(y_raw)

    print(f"Дизайн-матрица: {X.shape[0]} уникальных комбинаций × {X.shape[1]} признаков")
    print(f"id согласованы между planning/results/levels: OK\n")

    # ---------- обучаем обе модели ----------
    res_raw = _train_one(X, y_raw, cfg, "target=price_rub",
                         test_size=test_size, random_state=random_state)
    res_log = _train_one(X, y_log, cfg, "target=log(price_rub)",
                         test_size=test_size, random_state=random_state)
    results = [res_raw, res_log]

    # ---------- поправка Смэшинга для лог-модели ----------
    S = _smearing_factor(res_log)
    print(f"Smearing factor (лог-модель) S = {S:.4f}")
    print(f"  (обратное преобразование: y_rub = exp(y_log_pred) * S)\n")

    # ---------- метрики лог-модели в рублях (с поправкой) ----------
    y_true_rub = np.exp(res_log["y_test"])
    y_pred_rub_smearing = np.exp(res_log["y_pred_test"]) * S
    y_pred_rub_naive    = np.exp(res_log["y_pred_test"])   # без поправки — для сравнения

    log_metrics_rub        = _metrics(y_true_rub, y_pred_rub_smearing)
    log_metrics_rub_naive  = _metrics(y_true_rub, y_pred_rub_naive)

    print("Метрики на тестовой выборке (в рублях):")
    print(f"  Сырая модель:  RMSE={res_raw['metrics']['test']['RMSE']:.0f}  "
          f"MAE={res_raw['metrics']['test']['MAE']:.0f}  "
          f"R2={res_raw['metrics']['test']['R2']:.4f}")
    print(f"  Лог-модель (без поправки):  RMSE={log_metrics_rub_naive['RMSE']:.0f}  "
          f"MAE={log_metrics_rub_naive['MAE']:.0f}  "
          f"R2={log_metrics_rub_naive['R2']:.4f}")
    print(f"  Лог-модель (smearing S={S:.3f}):  RMSE={log_metrics_rub['RMSE']:.0f}  "
          f"MAE={log_metrics_rub['MAE']:.0f}  "
          f"R2={log_metrics_rub['R2']:.4f}")
    print(f"\nCV R2 (5-fold):")
    print(f"  Сырая: {res_raw['cv_r2_mean']:.4f} +- {res_raw['cv_r2_std']:.4f}")
    print(f"  Лог:   {res_log['cv_r2_mean']:.4f} +- {res_log['cv_r2_std']:.4f}")

    # ---------- графики ----------
    _plot_pred_vs_actual(res_raw, cfg, "regression_raw_pred_vs_actual.png",
                         log_scale=False)
    _plot_pred_vs_actual(res_log, cfg, "regression_log_pred_vs_actual.png",
                         log_scale=True, smearing_factor=S)

    _plot_residuals(res_raw, cfg, "regression_raw_residuals.png")
    _plot_std_residuals(res_raw, cfg, "regression_raw_std_residuals.png")
    _plot_normal_probability(res_raw, cfg, "regression_raw_normal_probability.png")

    _plot_residuals(res_log, cfg, "regression_log_residuals.png")
    _plot_std_residuals(res_log, cfg, "regression_log_std_residuals.png")
    _plot_normal_probability(res_log, cfg, "regression_log_normal_probability.png")

    _plot_residuals_by_feature(res_raw, levels_idx, cfg,
                               "regression_raw_residuals_by_feature.png")
    _plot_residuals_by_feature(res_log, levels_idx, cfg,
                               "regression_log_residuals_by_feature.png")

    _plot_coefficients(res_raw, cfg, "regression_raw_coefficients.png")
    _plot_coefficients(res_log, cfg, "regression_log_coefficients.png")

    # ---------- отчёты ----------
    df_metrics = _save_metrics_report(results, log_metrics_rub, S, cfg)
    print("\nСводка:")
    print(df_metrics.to_string(index=False))

    _save_coefficients(res_raw, cfg, "regression_raw_coefficients.csv")
    _save_coefficients(res_log, cfg, "regression_log_coefficients.csv")
    _save_ols_summary(X, y_log, cfg, "regression_log_ols_summary.txt")

    print("\nГотово. Все артефакты в output/target/")
    return {
        "results": results,
        "X": X, "y_raw": y_raw, "y_log": y_log,
        "feature_names": feature_names,
        "smearing_factor": S,
        "log_metrics_rub": log_metrics_rub,
        "log_metrics_rub_naive": log_metrics_rub_naive,
    }
