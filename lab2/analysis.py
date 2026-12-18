"""Воспроизводимый расчёт ЛР №2 на локальном CSV первой лабораторной."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "lab2" / "output"
sys.path.insert(0, str(ROOT / "lab1" / "src"))
from config import CONFIG
from matrix_visualization import build_matrices, load_matrices

NUM = CONFIG["num_ord_features"]
CAT = CONFIG["categorical_features"]
FACTORS = NUM + CAT
PRICE = CONFIG["target"]
SEED = 42
ALPHA = 0.05
SPLITS = ("train", "test", "extra")
SPLIT_NAMES = dict(zip(SPLITS, ("Обучение", "Тест", "Extra из Train")))


def read_data():
    raw = pd.read_csv(CONFIG["processed_csv"])
    raw.insert(0, "source_row", np.arange(1, len(raw) + 1))
    # Кодирование ЛР №1. Группировка по исходным значениям, до масштабирования.
    levels, planning, _ = build_matrices(raw, CONFIG)
    old_levels, old_planning, old_results = load_matrices(CONFIG)
    # Сверяем ID и индикаторы исходного снимка ЛР №1, но его шкалу не используем.
    pd.testing.assert_frame_equal(levels[CAT], old_levels[CAT])
    pd.testing.assert_frame_equal(planning.drop(columns=NUM), old_planning.drop(columns=NUM))
    offers = raw.merge(levels, on=FACTORS, how="left", validate="many_to_one")
    offers["issue"] = offers[NUM].apply(
        lambda row: ", ".join(row.index[~np.isfinite(row)]), axis=1
    )
    bad_price = ~np.isfinite(offers[PRICE]) | (offers[PRICE] <= 0)
    offers.loc[bad_price, "issue"] += " неположительная или нечисловая цена"
    offers.loc[offers[CAT].isna().any(axis=1), "issue"] += " пропуск категории"
    excluded = offers.loc[offers["issue"].ne(""),
                          ["source_row", "id", "source", PRICE, "issue", *FACTORS]]
    offers = offers.loc[offers["issue"].eq("")].drop(columns="issue").copy()
    assert offers["id"].notna().all()
    ids = offers["id"].unique()
    levels = levels.set_index("id").loc[lambda t: t.index.isin(ids)]
    planning = planning.set_index("id").loc[levels.index]
    prices = offers.groupby("id")[PRICE].agg(list).reindex(levels.index)
    assert prices.tolist() == old_results.set_index("id")[PRICE].loc[levels.index].tolist()
    pd.testing.assert_frame_equal(levels[NUM], planning[NUM], check_dtype=False)
    return raw, offers, excluded, levels, planning, prices


EXTRA_SIZE = 60


def origin_distance(design):
    assert design.columns[0] == "intercept" and design["intercept"].eq(1).all()
    return pd.Series(np.linalg.norm(design.iloc[:, 1:], axis=1), index=design.index)


def select_samples(levels, planning):
    # Единственные носители любого уровня должны быть представлены в обучении.
    required = levels.index[levels[CAT].apply(lambda s: ~s.duplicated(keep=False)).any(axis=1)]
    available = levels.index.difference(required)
    rng = np.random.default_rng(SEED)
    test = pd.Index(sorted(rng.choice(available, size=110, replace=False)), name="id")
    train = levels.index.difference(test)
    assert train.is_unique and test.is_unique and train.intersection(test).empty
    assert train.union(test).equals(levels.index) and len(test) == 110
    assert required.isin(train).all()
    assert all(set(levels.loc[train, c]) == set(levels[c]) for c in CAT)

    scaler = StandardScaler().fit(planning.loc[train, NUM])
    design = planning.astype(float).copy()
    design[NUM] = scaler.transform(design[NUM])
    design.insert(0, "intercept", 1.0)
    scaling = pd.DataFrame({"train_mean": scaler.mean_, "train_sd_ddof0": scaler.scale_}, index=NUM)
    np.testing.assert_allclose(design.loc[train, NUM].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(design.loc[train, NUM].std(ddof=0), 1, atol=1e-12)
    distance = origin_distance(design)
    ordered = distance.loc[train].sort_values(kind="stable")
    extra = ordered.index[:EXTRA_SIZE]
    membership = pd.Series("train", index=levels.index)
    membership.loc[test] = "test"
    is_extra = pd.Series(levels.index.isin(extra), index=levels.index)
    assert len(extra) == EXTRA_SIZE and extra.is_unique and extra.isin(train).all()
    assert extra.intersection(test).empty and is_extra.sum() == EXTRA_SIZE
    check = design.loc[train].drop(columns="intercept").pow(2).sum(axis=1).pow(.5)
    np.testing.assert_allclose(check, distance.loc[train])
    assert check.loc[extra].max() <= check.loc[train.difference(extra)].min()
    return SimpleNamespace(
        samples=dict(zip(SPLITS, (train, test, extra))), train=train, test=test, extra=extra,
        membership=membership, is_extra=is_extra, distance=distance, required=required,
        design=design, scaling=scaling,
    )


def fit_model(split):
    design = split.design
    x = design.loc[split.train].to_numpy()
    z = np.log(split.medians)
    y = z.loc[split.train].to_numpy()
    n, p = x.shape
    rank = np.linalg.matrix_rank(x)
    if rank != p:
        raise ValueError(f"Ранг X = {rank}, число параметров = {p}")
    G = x.T @ x
    rhs = x.T @ y
    beta = np.linalg.solve(G, rhs)
    C = np.linalg.solve(G, np.eye(p))
    ols = sm.OLS(y, x).fit()
    sklearn = LinearRegression().fit(x[:, 1:], y)
    np.testing.assert_allclose(beta, ols.params, atol=1e-10)
    np.testing.assert_allclose(beta, np.r_[sklearn.intercept_, sklearn.coef_], atol=1e-10)
    np.testing.assert_allclose(G @ beta, rhs, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(G @ C, np.eye(p), atol=1e-10)
    pred = design @ beta
    e = y - pred.loc[split.train].to_numpy()
    sse = e @ e
    tss = ((y - y.mean()) ** 2).sum()
    ss_reg = ((pred.loc[split.train] - y.mean()) ** 2).sum()
    np.testing.assert_allclose(tss, ss_reg + sse, atol=1e-10)
    df = n - p
    s2 = sse / df
    cov = s2 * C
    np.testing.assert_allclose(cov, ols.cov_params(), atol=1e-10)
    leverage = np.einsum("ij,jk,ik->i", x, C, x)
    np.testing.assert_allclose(leverage.sum(), p, atol=1e-10)
    usable = leverage < 1 - 1e-10
    std_e = np.full(n, np.nan)
    std_e[usable] = e[usable] / np.sqrt(s2 * (1 - leverage[usable]))
    return SimpleNamespace(
        design=design, x=x, z=z, y=y, n=n, p=p, rank=rank, G=G, rhs=rhs, beta=beta, C=C,
        ols=ols, sklearn=sklearn, pred=pred, sse=sse, ss_reg=ss_reg, df=df, s2=s2,
        cov=cov, leverage=leverage, std_e=std_e,
    )


def extra_variance(split, model):
    table = pd.DataFrame({"distance": split.distance.loc[split.extra]})
    table["median_rub"] = split.medians
    table["z"] = model.z
    table["z_mean"] = table.z.mean()
    table["deviation"] = table.z - table.z_mean
    table["squared"] = table.deviation ** 2
    df = len(table) - 1
    s0 = table.squared.sum() / df
    np.testing.assert_allclose(s0, table.z.var(ddof=1))
    return table, s0, df


def near_origin(split, model, variance_scale, df):
    design = split.design
    distance = origin_distance(design)
    ids = pd.Index([distance.idxmin()], name="id")
    x_star = design.loc[ids].to_numpy()
    variance = np.einsum("ij,jk,ik->i", x_star, variance_scale * model.C, x_star)
    estimate = x_star @ model.beta
    tcrit = stats.t.ppf(1 - ALPHA / 2, df)
    mean_width = tcrit * np.sqrt(variance)
    pred_width = tcrit * np.sqrt(variance + variance_scale)
    result = pd.DataFrame({
        "scope": "all_observed",
        "split": split.membership.loc[ids].to_numpy(),
        "distance": distance.loc[ids].to_numpy(),
        "z_hat": estimate, "var_mean": variance,
        "mean_lo": estimate - mean_width, "mean_hi": estimate + mean_width,
        "pred_lo": estimate - pred_width, "pred_hi": estimate + pred_width,
    }, index=ids)
    return result


def score(split, model):
    rows = []
    for label in ("train", "test"):
        ids = split.samples[label]
        z, e = model.z.loc[ids], (model.z - model.pred).loc[ids]
        mse = np.mean(e**2)
        r2 = 1 - np.sum(e**2) / np.sum((z - z.mean()) ** 2)
        rows.append((label, len(ids), r2, mse, np.sqrt(mse), np.mean(np.abs(e))))
    result = pd.DataFrame(rows, columns=["sample", "n", "R2", "MSE", "RMSE", "MAE"]).set_index("sample")
    np.testing.assert_allclose(result.at["train", "R2"], model.ols.rsquared)
    return result


def coefficient_intervals(model, covariance, df):
    se = np.sqrt(np.diag(covariance))
    t = model.beta / se
    critical = stats.t.ppf(1 - ALPHA / 2, df)
    return pd.DataFrame(
        {"beta": model.beta, "variance": se**2, "SE": se, "t": t,
         "p": 2 * stats.t.sf(abs(t), df),
         "lo": model.beta - critical * se, "hi": model.beta + critical * se},
        index=model.design.columns,
    )


def factor_tests(model):
    names = model.design.columns
    blocks = {name: [name] for name in NUM}
    blocks["cpu_brand + os"] = ["is_apple", *[n for n in names if n.startswith(("cpu_brand_", "os_"))]]
    blocks["gpu_type"] = [n for n in names if n.startswith("gpu_type_")]
    blocks["category"] = [n for n in names if n.startswith("category_")]
    rows = []
    for name, members in blocks.items():
        subset = names.get_indexer(members)
        b = model.beta[subset]
        cov = model.cov[np.ix_(subset, subset)]
        q = len(members)
        F = (b @ np.linalg.solve(cov, b)) / q
        reduced = np.delete(model.x, subset, axis=1)
        reduced_beta = np.linalg.lstsq(reduced, model.y, rcond=None)[0]
        np.testing.assert_allclose(F, (np.sum((model.y - reduced @ reduced_beta)**2) - model.sse)
                                   / (q * model.s2), atol=1e-10)
        rows.append((name, q, model.df, F, stats.f.isf(ALPHA, q, model.df),
                     stats.f.sf(F, q, model.df), ", ".join(members)))
    factors = pd.DataFrame(rows, columns=["factor", "df1", "df2", "F", "critical", "p", "terms"])
    return factors.set_index("factor")


def hypothesis_tests(model, s0, f0, groups):
    d1 = model.p - 1
    f_reg = (model.ss_reg / d1) / model.s2
    np.testing.assert_allclose(f_reg, model.ols.fvalue)
    # Номинальная шкала: отношение имело бы F-распределение при общей дисперсии.
    f_compare = model.s2 / s0
    # Однородность проверяем отдельно по фактическим ценам при одинаковых факторах.
    variance = groups.loc[groups.n == 2, "Si2"]
    k = len(variance)
    cochran = variance.max() / variance.sum()
    f_cut = stats.f.isf(ALPHA / k, 1, k - 1)
    critical = f_cut / (f_cut + k - 1)
    p_upper = min(1.0, k * stats.beta.sf(cochran, 0.5, (k - 1) / 2))
    np.testing.assert_allclose(critical, stats.beta.isf(ALPHA / k, 0.5, (k - 1) / 2))
    # Для всех групп с повторами ln(0) не определён. Отдельно проверяем группы
    # с тремя и более предложениями, без отбора по величине дисперсии.
    large = groups.loc[groups.n >= 3]
    bdf = len(large) - 1
    bartlett, bp = stats.bartlett(*large.log_prices)
    tests = pd.DataFrame(
        [(f_reg, stats.f.isf(ALPHA, d1, model.df), stats.f.sf(f_reg, d1, model.df), d1, model.df),
         (f_compare, stats.f.isf(ALPHA, model.df, f0), np.nan, model.df, f0),
         (cochran, critical, p_upper, 1, k - 1),
         (bartlett, stats.chi2.isf(ALPHA, bdf), bp, bdf, np.nan)],
        columns=["statistic", "critical", "p_or_upper_bound", "df1", "df2"],
        index=["F_regression", "F_scale_comparison", "Cochran", "Bartlett_n_ge_3"],
    )
    tests["alpha"] = ALPHA
    tests["scope"] = ["train", "nominal_only_overlapping_samples",
                      "extra_two_log_prices", "extra_three_or_more_log_prices"]
    return tests


def calculate():
    raw, offers, excluded, levels, planning, prices = read_data()
    split = select_samples(levels, planning)
    split.counts = prices.map(len)
    split.medians = prices.map(np.median)
    model = fit_model(split)
    assert model.n == len(levels) - len(split.test)
    extra_table, s0, f0 = extra_variance(split, model)
    groups = split.counts.loc[split.extra].rename("n").to_frame()
    groups = groups.loc[groups.n >= 2].copy()
    groups["log_prices"] = prices.loc[groups.index].map(np.log)
    groups["Si2"] = groups.log_prices.map(lambda z: np.var(z, ddof=1))
    for z, v in groups.loc[groups.n == 2, ["log_prices", "Si2"]].itertuples(index=False):
        np.testing.assert_allclose(v, (z[0] - z[1]) ** 2 / 2)
    center = near_origin(split, model, model.s2, model.df)
    library = model.ols.get_prediction(split.design.loc[center.index]).summary_frame(alpha=ALPHA)
    np.testing.assert_allclose(
        center.iloc[:, -4:].to_numpy(), library.iloc[:, [2, 3, 4, 5]].to_numpy(), atol=1e-10
    )
    lecture_cov = s0 * model.C
    lecture_center = near_origin(split, model, s0, f0)
    lecture_coefficients = coefficient_intervals(model, lecture_cov, f0)
    t0 = stats.t.isf(ALPHA / 2, f0)
    width = t0 * np.sqrt(lecture_center.var_mean + s0)
    np.testing.assert_allclose(lecture_center.pred_hi - lecture_center.pred_lo, 2 * width)
    np.testing.assert_allclose(lecture_cov, model.cov * (s0 / model.s2), atol=1e-12)
    np.testing.assert_allclose(lecture_center["var_mean"], center["var_mean"] * s0 / model.s2)
    metrics = score(split, model)
    coefficients = coefficient_intervals(model, model.cov, model.df)
    factors = factor_tests(model)
    tests = hypothesis_tests(model, s0, f0, groups)
    predictions = pd.DataFrame({
        "split": split.membership, "is_extra": split.is_extra, "n_source_prices": split.counts, "median_rub": split.medians,
        "z": model.z, "z_hat": model.pred, "residual": model.z - model.pred,
        "exp_z_hat_rub": np.exp(model.pred),
    }).loc[split.train.union(split.test)]
    residuals = predictions.loc[split.train, ["z_hat", "residual"]].assign(
        leverage=model.leverage, standardized=model.std_e,
    )
    accounting = offers[["source_row", "id", "source", PRICE]].copy()
    accounting["split"] = accounting["id"].map(split.membership)
    accounting["use"] = "Цена для медианы конфигурации"
    accounting["is_extra"] = accounting["id"].map(split.is_extra)
    omitted = excluded[["source_row", "id", "source", PRICE]].assign(
        split="excluded", is_extra=False, use="Нет значения фактора: " + excluded["issue"],
    )
    accounting = pd.concat([accounting, omitted]).sort_values("source_row")
    assert len(accounting) == len(raw) and accounting["source_row"].is_unique
    return SimpleNamespace(
        raw=raw, offers=offers, excluded=excluded, levels=levels, prices=prices, split=split,
        model=model, extra_table=extra_table, groups=groups, s0=s0, f0=f0, center=center, metrics=metrics,
        coefficients=coefficients, lecture_cov=lecture_cov, lecture_center=lecture_center,
        lecture_coefficients=lecture_coefficients, factors=factors, tests=tests, predictions=predictions,
        residuals=residuals, accounting=accounting,
    )


def save_tables(result):
    OUT.mkdir(exist_ok=True)
    d, m = result.split, result.model
    names = d.design.columns
    tables = {
        "matrix_levels": result.levels.assign(split=d.membership, is_extra=d.is_extra),
        "matrix_planning": d.design.assign(split=d.membership, is_extra=d.is_extra),
        "matrix_results": pd.DataFrame({
            "split": d.membership, "is_extra": d.is_extra, "n_available": d.counts,
            "prices_rub": result.prices.map(json.dumps),
            "median_rub": d.medians,
            "z": m.z,
        }),
        "standardization": d.scaling,
        "normal_equations": pd.DataFrame({"X_transpose_z": m.rhs, "beta": m.beta}, index=names),
        "information": pd.DataFrame(m.G, index=names, columns=names),
        "error_matrix": pd.DataFrame(m.C, index=names, columns=names),
        "coefficient_covariance": pd.DataFrame(m.cov, index=names, columns=names),
        "lecture_coefficient_covariance": pd.DataFrame(result.lecture_cov, index=names, columns=names),
        "coefficients": result.coefficients,
        "lecture_coefficients": result.lecture_coefficients,
        "predictions": result.predictions,
        "extra_s0": result.extra_table,
        "replicates_s0": result.groups[["n", "Si2"]].assign(
            cochran=result.groups.n.eq(2), bartlett=result.groups.n.ge(3), used_for_s0=False),
        "s0_summary": pd.DataFrame([{"n0": len(result.extra_table), "z_mean": result.extra_table.z.mean(), "f0": result.f0, "S0_squared": result.s0}]),
        "origin_interval": result.center,
        "lecture_origin_interval": result.lecture_center,
        "factor_tests": result.factors,
        "hypotheses": result.tests,
        "metrics": result.metrics,
        "residuals": result.residuals,
        "observation_accounting": result.accounting.set_index("source_row"),
        "excluded_observations": result.excluded.set_index("source_row"),
    }
    tables.update({f"{name}_ids": pd.DataFrame(index=ids) for name, ids in d.samples.items()})
    tables["train_ids"]["distance"] = d.distance
    tables["train_ids"]["is_extra"] = d.is_extra
    tables["extra_ids"]["distance"] = d.distance
    for filename, table in tables.items():
        table.to_csv(OUT / f"{filename}.csv", encoding="utf-8-sig",
                     index=filename != "s0_summary", index_label=table.index.name or "term")

