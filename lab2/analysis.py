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
SPLIT_NAMES = dict(zip(SPLITS, ("Обучение", "Тест", "Повторы")))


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


def select_samples(levels, planning, prices, offers):
    counts = prices.map(len)
    medians = prices.map(np.median)
    # Единственные носители любого уровня должны быть представлены в обучении.
    required = levels.index[levels[CAT].apply(lambda s: ~s.duplicated(keep=False)).any(axis=1)]
    candidates = levels.loc[counts.ge(2) & ~levels.index.isin(required), ["category"]].copy()
    candidates["price_quartile"] = pd.qcut(medians.loc[candidates.index], 4, labels=False) + 1
    sizes = candidates.groupby(["price_quartile", "category"]).size()
    expected = 60 * sizes / sizes.sum()
    quota = expected.astype(int)
    remainder = (expected - quota).sort_values(ascending=False, kind="stable")
    quota.loc[remainder.index[:60 - quota.sum()]] += 1
    rng = np.random.default_rng(SEED)
    extra = pd.Index(sorted(
        idx
        for key, block in candidates.groupby(["price_quartile", "category"])
        for idx in rng.choice(block.index, size=quota.loc[key], replace=False)
    ), name="id")
    available = levels.index.difference(extra).difference(required)
    test = pd.Index(sorted(rng.choice(available, size=110, replace=False)), name="id")
    train = levels.index.difference(extra).difference(test)
    samples = dict(zip(SPLITS, (train, test, extra)))
    membership = pd.concat([pd.Series(key, index=ids) for key, ids in samples.items()])
    assert membership.index.is_unique and membership.sort_index().index.equals(levels.index)
    assert len(extra) == 60 and len(test) == 110 and required.isin(train).all()
    assert all(set(levels.loc[train, c]) == set(levels[c]) for c in CAT)

    pairs = []
    for _, group in offers.loc[offers["id"].isin(extra)].groupby("id"):
        rows = np.sort(rng.choice(group["source_row"], size=2, replace=False))
        pairs.append(group.set_index("source_row").loc[rows].reset_index())
    selected = pd.concat(pairs, ignore_index=True)
    assert selected.groupby("id").size().eq(2).all() and len(selected) == 120

    scaler = StandardScaler().fit(planning.loc[train, NUM])
    design = planning.astype(float).copy()
    design[NUM] = scaler.transform(design[NUM])
    design.insert(0, "intercept", 1.0)
    scaling = pd.DataFrame({"train_mean": scaler.mean_, "train_sd_ddof0": scaler.scale_}, index=NUM)
    np.testing.assert_allclose(design.loc[train, NUM].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(design.loc[train, NUM].std(ddof=0), 1, atol=1e-12)
    strata = pd.crosstab(candidates["price_quartile"], candidates["category"])
    sampled_strata = pd.crosstab(candidates.loc[extra, "price_quartile"],
                                candidates.loc[extra, "category"])
    return SimpleNamespace(
        samples=samples, train=train, test=test, extra=extra, membership=membership.sort_index(),
        counts=counts, medians=medians, required=required, selected=selected, design=design,
        scaling=scaling, strata=strata, sampled_strata=sampled_strata,
        price_ranges=medians.loc[candidates.index].groupby(candidates["price_quartile"]).agg(["min", "max"]),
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


def replicate_variance(selected):
    # Строки внутри каждой пары уже отсортированы по номеру исходной записи.
    first, second = (selected.iloc[offset::2].set_index("id") for offset in range(2))
    assert first.index.equals(second.index)
    table = pd.DataFrame(index=first.index)
    for j, rows in enumerate((first, second), start=1):
        table[f"row_{j}"] = rows["source_row"]
        table[f"source_{j}"] = rows["source"]
        table[f"y_{j}_rub"] = rows[PRICE]
        table[f"z_{j}"] = np.log(rows[PRICE])
    table["z_mean"] = table[["z_1", "z_2"]].mean(axis=1)
    for j in (1, 2):
        table[f"d_{j}"] = table[f"z_{j}"] - table["z_mean"]
        table[f"d_{j}_squared"] = table[f"d_{j}"] ** 2
    table["Si2"] = table["d_1_squared"] + table["d_2_squared"]
    np.testing.assert_allclose(table["Si2"], (table["z_1"] - table["z_2"]) ** 2 / 2)
    s0 = table["Si2"].mean()
    return table, s0, len(table)


def near_origin(split, model, variance_scale, df):
    design = split.design
    distance = pd.Series(np.linalg.norm(design.iloc[:, 1:], axis=1), index=design.index)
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


def hypothesis_tests(model, s0, f0, replicate):
    d1 = model.p - 1
    f_reg = (model.ss_reg / d1) / model.s2
    np.testing.assert_allclose(f_reg, model.ols.fvalue)
    # Номинальная шкала: отношение имело бы F-распределение при общей дисперсии.
    f_compare = model.s2 / s0
    variance = replicate["Si2"]
    cochran = variance.max() / variance.sum()
    f_cut = stats.f.isf(ALPHA / f0, 1, f0 - 1)
    critical = f_cut / (f_cut + f0 - 1)
    p_upper = min(1.0, f0 * stats.beta.sf(cochran, 0.5, (f0 - 1) / 2))
    np.testing.assert_allclose(critical, stats.beta.isf(ALPHA / f0, 0.5, (f0 - 1) / 2))
    tests = pd.DataFrame(
        [(f_reg, stats.f.isf(ALPHA, d1, model.df), stats.f.sf(f_reg, d1, model.df), d1, model.df),
         (f_compare, stats.f.isf(ALPHA, model.df, f0), np.nan, model.df, f0),
         (cochran, critical, p_upper, 1, f0 - 1)],
        columns=["statistic", "critical", "p_or_upper_bound", "df1", "df2"],
        index=["F_regression", "F_scale_comparison", "Cochran"],
    )
    tests["alpha"] = ALPHA
    return tests


def calculate():
    raw, offers, excluded, levels, planning, prices = read_data()
    split = select_samples(levels, planning, prices, offers)
    model = fit_model(split)
    pairs, s0, f0 = replicate_variance(split.selected)
    center = near_origin(split, model, model.s2, model.df)
    library = model.ols.get_prediction(split.design.loc[center.index]).summary_frame(alpha=ALPHA)
    np.testing.assert_allclose(
        center.iloc[:, -4:].to_numpy(), library.iloc[:, [2, 3, 4, 5]].to_numpy(), atol=1e-10
    )
    lecture_cov = s0 * model.C
    lecture_center = near_origin(split, model, s0, f0)
    lecture_coefficients = coefficient_intervals(model, lecture_cov, f0)
    np.testing.assert_allclose(lecture_cov, model.cov * (s0 / model.s2), atol=1e-12)
    np.testing.assert_allclose(lecture_center["var_mean"], center["var_mean"] * s0 / model.s2)
    metrics = score(split, model)
    coefficients = coefficient_intervals(model, model.cov, model.df)
    factors = factor_tests(model)
    tests = hypothesis_tests(model, s0, f0, pairs)
    predictions = pd.DataFrame({
        "split": split.membership, "n_source_prices": split.counts, "median_rub": split.medians,
        "z": model.z, "z_hat": model.pred, "residual": model.z - model.pred,
        "exp_z_hat_rub": np.exp(model.pred),
    }).loc[split.train.union(split.test)]
    residuals = predictions.loc[split.train, ["z_hat", "residual"]].assign(
        leverage=model.leverage, standardized=model.std_e,
    )
    accounting = offers[["source_row", "id", "source", PRICE]].copy()
    accounting["split"] = accounting["id"].map(split.membership)
    accounting["use"] = "Цена для медианы конфигурации"
    extra_mask = accounting["split"].eq("extra")
    accounting.loc[extra_mask, "use"] = "Сверх двух повторов по дизайну"
    accounting.loc[accounting["source_row"].isin(split.selected["source_row"]), "use"] = "Пара для S0²"
    omitted = excluded[["source_row", "id", "source", PRICE]].assign(
        split="excluded", use="Нет значения фактора: " + excluded["issue"],
    )
    accounting = pd.concat([accounting, omitted]).sort_values("source_row")
    assert len(accounting) == len(raw) and accounting["source_row"].is_unique
    return SimpleNamespace(
        raw=raw, offers=offers, excluded=excluded, levels=levels, prices=prices, split=split,
        model=model, pairs=pairs, s0=s0, f0=f0, center=center, metrics=metrics,
        coefficients=coefficients, lecture_cov=lecture_cov, lecture_center=lecture_center,
        lecture_coefficients=lecture_coefficients, factors=factors, tests=tests, predictions=predictions,
        residuals=residuals, accounting=accounting,
    )


def save_tables(result):
    OUT.mkdir(exist_ok=True)
    d, m = result.split, result.model
    names = d.design.columns
    tables = {
        "matrix_levels": result.levels.assign(split=d.membership),
        "matrix_planning": d.design.assign(split=d.membership),
        "matrix_results": pd.DataFrame({
            "split": d.membership, "n_available": d.counts,
            "prices_rub": result.prices.map(json.dumps),
            "median_rub": d.medians.where(d.membership.ne("extra")),
            "z": m.z.where(d.membership.ne("extra")),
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
        "replicates_s0": result.pairs,
        "s0_summary": pd.DataFrame([{"N0": len(result.pairs), "m": 2, "f0": result.f0, "S0_squared": result.s0}]),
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
    for filename, table in tables.items():
        table.to_csv(OUT / f"{filename}.csv", encoding="utf-8-sig",
                     index=filename != "s0_summary", index_label=table.index.name or "term")

