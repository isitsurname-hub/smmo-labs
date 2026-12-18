"""Графики для исполняемого отчёта ЛР №2."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analysis import ALPHA, NUM, OUT, SPLIT_NAMES

BLUE, ORANGE, TEAL, RED = "#24578B", "#B45B1E", "#087D75", "#B33D4B"
SPLIT_COLORS = [BLUE, ORANGE, TEAL]
FACTOR_LABELS = [
    "ОЗУ, ГБ", "Накопитель, ГБ", "Диагональ, дюймы", "Рейтинг CPU, баллы",
    "Рейтинг GPU, баллы", "Класс экрана, порядковый код",
]
METRIC_LABELS = ["R², доля", "MSE, лог-ед.²", "RMSE, лог-ед.", "MAE, лог-ед."]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 145, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.19,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    file = OUT / f"{name}.png"
    fig.savefig(file, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return file


def workflow(r):
    fig, ax = plt.subplots(figsize=(11, 3.1), layout="constrained")
    ax.axis("off")
    boxes = [
        (0.09, 0.50, f"CSV ЛР №1\n{len(r.raw)} предложений", BLUE),
        (0.32, 0.50, f"Проверка и группировка\n{len(r.levels)} конфигураций", BLUE),
        (0.59, 0.50, f"Обучение · {len(r.split.train)}\nСтандартизация и МНК", BLUE),
        (0.59, 0.81, f"Тест · {len(r.split.test)}\nОценка прогноза", ORANGE),
        (0.59, 0.19, f"Extra · {len(r.split.extra)} из Train\nБлижайшие к нулю", TEAL),
        (0.87, 0.50, "G, C, коэффициенты\nи остатки", BLUE),
        (0.87, 0.81, "R², MSE,\nRMSE и MAE", ORANGE),
        (0.87, 0.19, "S₀² и условные\nинтервалы", TEAL),
    ]
    edges = [(0, 1), (1, 2), (1, 3), (2, 5), (3, 6), (4, 7)]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.annotate("", (.59, .29), (.59, .40),
                arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.4})
    for left, right in edges:
        x1, y1, *_ = boxes[left]
        x2, y2, *_ = boxes[right]
        ax.annotate("", (x2 - 0.097, y2), (x1 + 0.097, y1),
                    arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.4})
    for x, y, label, color in boxes:
        ax.text(x, y, label, ha="center", va="center", color=color, fontsize=11,
                bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F4F7FA", "edgecolor": color})
    return save(fig, "workflow")


def samples(r):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    d = r.split
    labels = [SPLIT_NAMES[name] for name in d.samples]
    counts = [len(ids) for ids in d.samples.values()]
    bars = axes[0].bar(labels, counts, color=SPLIT_COLORS)
    axes[0].bar_label(bars, padding=3)
    axes[0].set(title="Обучение, тест и подмножество обучения", ylabel="Количество конфигураций",
                ylim=(0, 1.17 * max(counts)))
    frequencies = d.counts.value_counts().sort_index()
    bars = axes[1].bar(frequencies.index, frequencies, color=BLUE)
    axes[1].bar_label(bars, padding=3)
    axes[1].set(title="Дублирование до разделения", xlabel="Цен на конфигурацию",
                ylabel="Количество конфигураций", ylim=(0, 1.16 * max(frequencies)),
                xticks=range(1, max(frequencies.index) + 1))
    return save(fig, "samples")


def extra_sampling(r):
    fig, ax = plt.subplots(figsize=(10.5, 2.4), layout="constrained")
    ax.axis("off")
    steps = [
        f"Обучение\n{len(r.split.train)} конфигураций",
        "18 регрессоров\nбез константы",
        "Сортировка\nпо расстоянию до 0",
        f"Extra · {len(r.split.extra)} точек\nот {r.extra_table.distance.min():.4f} до {r.extra_table.distance.max():.4f}",
    ]
    xs = np.linspace(0.11, 0.88, 4)
    for left, right in zip(xs[:-1], xs[1:]):
        ax.annotate("", (right - 0.113, 0.52), (left + 0.113, 0.52),
                    arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.5})
    for x, label in zip(xs, steps):
        ax.text(x, 0.52, label, ha="center", va="center", fontsize=11, color=TEAL,
                bbox={"boxstyle": "round,pad=0.6", "facecolor": "#ECF8F5", "edgecolor": TEAL})
    return save(fig, "extra_sampling")


def matrix(values, labels, name, title, unit):
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    limit = np.max(abs(values))
    img = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.grid(False)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    ax.set(title=title, xlabel="Столбец регрессора", ylabel="Строка регрессора")
    fig.colorbar(img, ax=ax, shrink=0.8, label=unit)
    return save(fig, name)


def predictions(r):
    fig, ax = plt.subplots(figsize=(6.1, 5), layout="constrained")
    data = r.predictions
    for (sample, label), color in zip(list(SPLIT_NAMES.items())[:2], SPLIT_COLORS):
        subset = data.loc[data["split"].eq(sample)]
        ax.scatter(subset["z"], subset["z_hat"], s=18, alpha=.56, label=label, color=color)
    limits = (data[["z", "z_hat"]].min().min(), data[["z", "z_hat"]].max().max())
    ax.plot(limits, limits, "--", color="#64748B", label="Точное совпадение")
    ax.set(title="Прогноз и фактический отклик", xlabel="ln медианной цены",
           ylabel="Прогноз ln медианной цены")
    ax.legend()
    return save(fig, "actual_vs_predicted")


def replicate_variances(r):
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    v = r.extra_table.squared
    position = np.arange(1, len(v) + 1)
    ax.plot(position, v, "o", ms=4, color=TEAL, label="Квадрат отклонения от среднего")
    ax.axhline(r.s0, color=ORANGE, ls="--", label=f"S₀² = {r.s0:.5f}")
    ax.annotate(f"ID {v.idxmax()}", (position[v.argmax()], v.max()),
                xytext=(16, -3), textcoords="offset points")
    ax.set(title="Отклонения логарифмов медианных цен в Extra",
           xlabel="Номер точки по возрастанию расстояния до нуля", ylabel="Квадрат отклонения, лог-ед.²")
    ax.set_ylim(bottom=-0.004)
    ax.legend()
    return save(fig, "replicate_variances")


def metrics(r):
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3), layout="constrained")
    for ax, col, unit in zip(axes, ["R2", "MSE", "RMSE", "MAE"], METRIC_LABELS):
        vals = r.metrics[col]
        bars = ax.bar(["Обучение", "Тест"], vals, color=SPLIT_COLORS[:2])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(title=unit, ylim=(0, 1.20 * vals.max()))
        ax.tick_params(axis="x", labelsize=8)
    return save(fig, "metrics")


def hypotheses(r):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 2.8), layout="constrained")
    for ax, key, title in zip(axes, ["F_regression", "F_scale_comparison"],
                              ["Значимость регрессии", "Формальное сравнение дисперсий"]):
        value, critical = r.tests.loc[key, ["statistic", "critical"]]
        ax.scatter(value, 0, color=BLUE, s=55, label=f"F = {value:.3f}", zorder=4)
        ax.axvline(critical, color=RED, ls="--", label=f"Порог = {critical:.3f}")
        ax.axvspan(critical, max(value, critical) * 1.15, color=RED, alpha=.11)
        ax.set(title=title, xlabel="Статистика F, отношение дисперсий",
               xlim=(min(1, value * .90, critical * .95), max(value, critical) * 1.15),
               yticks=[], xscale="log")
        ax.legend(loc="upper left", fontsize=8)
    return save(fig, "hypotheses")


def coefficient_intervals(r):
    fig, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
    c = r.lecture_coefficients.drop(index="intercept")
    ax.errorbar(c["beta"], np.arange(len(c)), xerr=c["hi"] - c["beta"],
                fmt="o", color=BLUE, ms=4, capsize=3)
    ax.axvline(0, color=RED, ls="--", lw=1.1)
    ax.set_yticks(np.arange(len(c)), c.index, fontsize=9)
    ax.invert_yaxis()
    ax.set(title="Коэффициенты и условные 95%-е интервалы по S₀²",
           xlabel="Изменение ln цены на единицу кодированного регрессора")
    return save(fig, "coefficient_intervals")


def origin_intervals(r):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    intervals = [(r.lecture_center.iloc[0], TEAL, "Лекционная шкала S₀²"),
                 (r.center.iloc[0], BLUE, "Остаточная шкала МНК")]
    for y, (row, color, label) in enumerate(intervals):
        ax.errorbar(row.z_hat, y, xerr=row.mean_hi - row.z_hat,
                    fmt="o", color=color, capsize=4, label=label)
    ax.set_yticks([0, 1], [label for _, _, label in intervals])
    ax.set(title=f"Условные 95%-е интервалы среднего отклика · ID {r.center.index[0]}",
           xlabel="Прогноз ln медианной цены", ylim=(1.45, -0.45))
    return save(fig, "origin_intervals")


def factor_tests(r):
    fig, ax = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
    p = r.factors["p"]
    log_p = -np.log10(p)
    ax.barh(p.index, log_p, color=np.where(p < ALPHA, BLUE, "#9CAFC2"))
    ax.axvline(-np.log10(ALPHA), color=RED, ls="--", label="Номинальный α = 0,05")
    ax.invert_yaxis()
    ax.set(title="Частные F-тесты факторов и блоков", xlabel="−log₁₀ номинального p")
    ax.legend()
    return save(fig, "factor_tests")


def extra_variances(r):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    labels = ["1 · Ближе к нулю", "2 · Дальше от нуля"]
    colors = [TEAL, BLUE]
    ax = axes[0, 0]
    boxes = ax.boxplot(r.group_z, patch_artist=True, medianprops={"color": ORANGE, "lw": 2})
    for box, color in zip(boxes["boxes"], colors):
        box.set(facecolor=color, alpha=.55)
    ax.set_xticks([1, 2], labels)
    ax.set(title="Разброс отклика в Extra", ylabel="Логарифм медианной цены")
    ax = axes[0, 1]
    v = r.groups.variance
    bars = ax.bar(labels, v, color=colors, width=.6)
    ax.bar_label(bars, fmt="%.5f", padding=3)
    ax.set(title="Выборочные дисперсии", ylabel="Дисперсия, лог-ед.²",
           ylim=(0, 1.2 * v.max() or 1))
    for ax, z, label, color in zip(axes[1], r.group_z, labels, colors):
        theory, ordered = stats.probplot(z, dist="norm", fit=False)
        slope, shift = np.polyfit(theory, ordered, 1)
        ax.scatter(theory, ordered, s=22, alpha=.75, color=color)
        ax.plot(theory, slope * theory + shift, "--", color=RED)
        ax.set(title=f"Q–Q график · {label}", xlabel="Квантили N(0, 1)", ylabel="Квантили отклика")
    return save(fig, "extra_variances")


def residuals(r):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    data = r.residuals
    ax = axes[0, 0]
    ax.scatter(data["z_hat"], data["residual"], s=13, alpha=.5, color=BLUE)
    ax.axhline(0, color=RED, ls="--")
    ax.set(title="Остатки относительно прогноза", xlabel="Прогноз ln медианной цены",
           ylabel="Остаток, лог-ед.")
    ax = axes[0, 1]
    (theory, ordered), (slope, shift, _) = stats.probplot(data["standardized"].dropna(), dist="norm")
    ax.scatter(theory, ordered, s=13, alpha=.6, color=BLUE)
    ax.plot(theory, slope * theory + shift, "--", color=RED)
    ax.set(title="Q–Q график", xlabel="Квантили N(0, 1)", ylabel="Квантили стандарт. остатков")
    ax = axes[1, 0]
    ax.hist(data["residual"], bins=25, color=BLUE, edgecolor="white")
    ax.set(title="Распределение остатков", xlabel="Остаток, лог-ед.", ylabel="Конфигураций")
    ax = axes[1, 1]
    ax.scatter(data["z_hat"], data["standardized"], s=13, alpha=.5, color=BLUE)
    ax.axhline(0, color="#64748B", ls="--", lw=1)
    for line in [-3, 3]:
        ax.axhline(line, color=RED, ls="--", lw=1)
    ax.set(title="Стандартизированные остатки", xlabel="Прогноз ln медианной цены",
           ylabel="Остаток в долях стандартной ошибки")
    return save(fig, "residuals")


def residuals_by_factor(r):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    data = r.residuals
    for ax, name, label in zip(axes.flat, NUM, FACTOR_LABELS):
        x = r.levels.loc[data.index, name]
        ax.scatter(x, data["residual"], s=13, alpha=.42, color=BLUE)
        ax.axhline(0, color=RED, ls="--")
        ax.set(xlabel=label, ylabel="Остаток, лог-ед.")
    return save(fig, "residuals_by_factor")

