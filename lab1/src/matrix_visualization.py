"""Матрицы уровней, планирования и результатов.

Матрицы хранятся в output/target/:
  matrix_levels.csv    — уникальные комбинации факторов (num_ord + cat)
  matrix_planning.csv  — матрица регрессоров X для уникальных комбинаций
                         (num_ord + is_apple + one-hot cat без опорных)
  matrix_results.csv   — для каждого id хранится JSON-список всех цен,
                         соответствующих данной уникальной комбинации.

Одна строка levels/planning = одна уникальная комбинация признаков.
Дубликаты исходных наблюдений не размножают levels/planning, а попадают
в список price_rub в matrix_results.csv.

Коллинеарные признаки cpu_brand_Apple и os_macOS заменены одним
бинарным признаком is_apple — устраняет совершенную мультиколлинеарность.

modeling.py читает planning и results из этих CSV. Для линейной регрессии
список цен по каждой уникальной комбинации агрегируется в медиану.
"""

import json

import pandas as pd


# ============================================================
# Построение трёх матриц
# ============================================================
def build_matrices(df, cfg):
    """Возвращает (levels, X, Y) для уникальных комбинаций признаков.

    levels — num_ord + cat + id
    X      — num_ord + is_apple + one-hot cat (без опорных) + id
    Y      — id + target, где target — Python-список цен

    Одна строка соответствует одной уникальной комбинации признаков.
    """
    target = cfg["target"]
    num_ord = cfg["num_ord_features"]
    cat_feats = cfg["categorical_features"]
    feature_cols = num_ord + cat_feats

    df = df.reset_index(drop=True).copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")

    # ---------- группировка по всем признакам ----------
    grouped = (
        df.groupby(feature_cols, dropna=False)[target]
          .agg(lambda s: [float(v) for v in s.dropna().tolist()])
          .reset_index()
    )
    # убираем группы, где не осталось ни одной цены
    grouped = grouped[grouped[target].apply(len) > 0].reset_index(drop=True)
    grouped["id"] = range(len(grouped))

    # ---------- 1. Матрица уровней ----------
    levels = grouped[["id"] + feature_cols].copy()

    # ---------- 2. Матрица планирования ----------
    X_num = grouped[num_ord].astype(float)

    X_cat = pd.get_dummies(
        grouped[cat_feats].astype(str),
        prefix=cat_feats,
        dtype=float,
    )

    # 2.1. удаляем первую (опорную) категорию в каждом блоке
    for c in cat_feats:
        cols = [col for col in X_cat.columns if col.startswith(c + "_")]
        if len(cols) > 1:
            X_cat = X_cat.drop(columns=[cols[0]])

    # 2.2. убираем коллинеарные cpu_brand_Apple и os_macOS
    for col in ("cpu_brand_Apple", "os_macOS"):
        if col in X_cat.columns:
            X_cat = X_cat.drop(columns=[col])

    # 2.3. вместо них — один бинарный признак is_apple
    is_apple = (
        (grouped["cpu_brand"].astype(str) == "Apple")
        | (grouped["os"].astype(str) == "macOS")
    ).astype(int)

    # 2.4. собираем матрицу
    X = pd.concat(
        [grouped[["id"]], X_num, is_apple.rename("is_apple"), X_cat],
        axis=1,
    )

    # ---------- 3. Матрица результатов ----------
    # target в Y — Python-список цен для данной уникальной комбинации
    Y = grouped[["id", target]].copy()

    return levels, X, Y


# ============================================================
# Сохранение / загрузка
# ============================================================
def save_matrices(df, cfg):
    """Строит и сохраняет три матрицы в output/target/."""
    levels, X, Y = build_matrices(df, cfg)

    path = cfg["output_target_dir"]
    path.mkdir(parents=True, exist_ok=True)

    levels.to_csv(path / "matrix_levels.csv", index=False, encoding="utf-8-sig")
    X.to_csv(path / "matrix_planning.csv", index=False, encoding="utf-8-sig")

    # список цен сохраняем как JSON-строку, чтобы CSV читался обратно без потерь
    Y_out = Y.copy()
    Y_out[cfg["target"]] = Y_out[cfg["target"]].apply(
        lambda lst: json.dumps(lst, ensure_ascii=False)
    )
    Y_out.to_csv(path / "matrix_results.csv", index=False, encoding="utf-8-sig")

    print(f">>> Матрицы сохранены в {path}/:")
    print(f"    matrix_levels.csv   {levels.shape[0]:>4} × {levels.shape[1]}  (уникальных комбинаций)")
    print(f"    matrix_planning.csv {X.shape[0]:>4} × {X.shape[1]}")
    print(f"    matrix_results.csv  {Y_out.shape[0]:>4} × {Y_out.shape[1]}  (target = JSON-список цен)")

    return levels, X, Y


def load_matrices(cfg):
    """Читает три матрицы из output/target/.

    matrix_results.csv: колонка target содержит JSON-список цен.
    После чтения target снова становится Python-списком.

    Проверяет соответствие id между матрицами.
    Возвращает (levels, X, Y) с id в колонке 'id'.
    """
    path = cfg["output_target_dir"]
    target = cfg["target"]

    levels = pd.read_csv(path / "matrix_levels.csv")
    X = pd.read_csv(path / "matrix_planning.csv")
    Y = pd.read_csv(path / "matrix_results.csv")

    # JSON-список -> Python-список
    def _parse_prices(value):
        if isinstance(value, str):
            return json.loads(value)
        return [value]

    Y[target] = Y[target].apply(_parse_prices)

    if not (X["id"].values == Y["id"].values).all():
        raise ValueError("id в matrix_planning и matrix_results не совпадают")
    if not (X["id"].values == levels["id"].values).all():
        raise ValueError("id в matrix_planning и matrix_levels не совпадают")

    return levels, X, Y