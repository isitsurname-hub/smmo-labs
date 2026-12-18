"""Выполняет оба ноутбука и экспортирует вывод report.ipynb в report.md."""
import base64
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

import nbformat as nb
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
cells = []


def section(text):
    cells.append(nb.v4.new_markdown_cell(text.strip()))


def code(text, *figures):
    cells.append(nb.v4.new_code_cell(text.strip(), metadata={"figures": list(figures)}))


section(r"""
# ЛР №2. Проверка гипотез о модели цены ноутбуков

Цель работы — применить классический линейный регрессионный анализ к ценам ноутбуков. Порядок расчёта задан ФОС, раздел «Лабораторная работа №2». Источники теории — [ML_1](../ML_1.pptx) (регрессия и пассивные данные), [ML_2](../ML_2.pptx) (МНК и матрицы), [ML_3](../ML_3.pptx) (статистические проверки).

## Схема работы

Конфигурация — сочетание десяти исходных факторов. Все цены одной конфигурации попадают вместе в обучение или тест. Дополнительная выборка Extra входит в обучение. [Код и выполненные ячейки](report.ipynb).
""")

code("""
from pathlib import Path
import sys
import numpy as np
from scipy import stats
from IPython.display import display, Image, Markdown

folder = next(p / "lab2" for p in (Path.cwd(), *Path.cwd().parents)
              if (p / "lab2" / "analysis.py").is_file())
sys.path.insert(0, str(folder))
from analysis import ALPHA, NUM, SPLIT_NAMES, calculate, save_tables
import plots

r = calculate()
d, m = r.split, r.model
names = d.design.columns
save_tables(r)

def figure(path):
    display(Image(filename=str(path)))

def text(message):
    display(Markdown(message))

def rub(value):
    return f"{value:,.0f}".replace(",", " ")

def table(headers, rows):
    def row(values):
        return "| " + " | ".join(str(value).replace("|", "&#124;") for value in values) + " |"
    text("\\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)]))

figure(plots.workflow(r))
""", "workflow")

section(r"""
## 1. Модель и матрицы

Для каждой конфигурации берём $z_i=\ln(\operatorname{median}_j y_{ij})$, где $y_{ij}$ — цена в рублях. Сохраняем главное уравнение [ЛР №1](../lab1/src/modeling.py) и её кодирование. В модели только эффекты первой степени, 18 регрессоров и константа. По ML_2, слайды 12–15, уровни — исходные признаки, планирование — кодированные признаки, результаты — зарегистрированные цены и отклик. Лекция усредняет параллельные отклики. Здесь агрегация медианой сохраняет постановку ЛР №1.

$$x_{ij}=\frac{u_{ij}-\mu_{j,\text{train}}}{\sigma_{j,\text{train}}}.$$

Стандартизируем шесть числовых и порядковых признаков по обучению, индикаторы кодируем 0/1. Опорные уровни — AMD для CPU, discrete_amd для GPU, DOS для ОС и business для категории. Apple CPU и macOS имеют общий индикатор. Единственный Windows 10 закреплён в обучении. После разделения выбираем в обучении 60 точек с наименьшими расстояниями $d_i=\sqrt{\sum_{j=1}^{18}x_{ij}^2}$. Нуль соответствует средним обучающим значениям и опорным категориям. Константа, цены и число предложений в отборе не участвуют. Seed разделения — 42.
""")

code("""
idx = d.train[0]
levels, x = r.levels.loc[idx], d.design.loc[idx]
mu, sd = d.scaling.loc["ram_gb"]
active = [name for name in names[7:] if x[name] == 1]
table(["ID", "ОЗУ, ГБ", "Накопитель, ГБ", "Процессор", "ОС", "Категория"],
      [[idx, levels.ram_gb, levels.storage_gb, levels.cpu_brand, levels.os, levels.category]])
table(["Единица", "ОЗУ", "Накопитель", "Диагональ", "Рейтинг CPU", "Рейтинг GPU", "Экран"],
      [[f"{x[name]:.4f}" for name in names[:7]]])
text(f"ОЗУ в плане: ({levels.ram_gb:g} − {mu:.3f}) / {sd:.3f} = **{x.ram_gb:.4f}**. "
     f"Единичные индикаторы: {', '.join(active)}. Остальные равны 0. "
     f"Медиана цен для ID {idx} равна **{rub(d.medians[idx])} руб.**, отклик — **{m.z[idx]:.4f}**.")
table(["Выборка", "Конфигураций", "Цен в расчёте"], [
    [SPLIT_NAMES[key], len(ids), d.counts.loc[ids].sum()]
    for key, ids in d.samples.items()
])
figure(plots.samples(r))
text(f"Из {len(r.raw)} предложений исключены {len(r.excluded)} с пропуском cpu_rate "
     f"(строки {', '.join(map(str, r.excluded.source_row))}, без заголовка). "
     f"Все {len(d.extra)} точек Extra входят в обучение. "
     f"В обучении по одной медиане на каждую из {m.n} конфигураций.")
""", "samples")

section("""
[Уровни](output/matrix_levels.csv) · [Планирование](output/matrix_planning.csv) · [Результаты](output/matrix_results.csv) · [Учёт строк](output/observation_accounting.csv) · [Исключения](output/excluded_observations.csv) · [ID обучения](output/train_ids.csv) · [ID теста](output/test_ids.csv) · [ID Extra](output/extra_ids.csv) · [Стандартизация](output/standardization.csv)
""")

section(r"""
## 2. Информационная матрица и матрица ошибок

По ML_2, слайд 15, составляем нормальные уравнения для обучающей матрицы $X$ со столбцом единиц. $G$ хранит скалярные произведения столбцов, а $C$ задаёт дисперсии и ковариации с точностью до множителя (п. 5).

$$G=X^TX,\qquad C=G^{-1},\qquad G\widehat b=X^Tz.$$
""")

code("""
text(f"$X$ имеет размер {m.n} × {m.p} и полный ранг. "
     f"$G$ и $C$ имеют размер {m.p} × {m.p}. $G_{{00}}$ = {m.G[0, 0]:g} — сумма квадратов единиц.")
figure(plots.matrix(m.G, names, "information", "Информационная матрица G",
                    "Сумма произведений регрессоров"))
figure(plots.matrix(m.C, names, "error_matrix", "Матрица ошибок C",
                    "Элементы обратной матрицы G"))
""", "information", "error_matrix")

section("""
[Матрица G](output/information.csv) · [Матрица C](output/error_matrix.csv) · [Система нормальных уравнений](output/normal_equations.csv)
""")

section(r"""
## 3. Прогноз целевой функции

Умножаем строку плана на оценки коэффициентов: $\hat z_i=x_i^T\hat b$. Обратный прогноз в рублях — $\exp(\hat z_i)$ без поправки Смэшинга. Он не обязательно равен средней цене в рублях.
""")

code("""
products = x.to_numpy() * m.beta
text(f"Для ID {idx} первые вклады — {products[0]:.4f} от константы и "
     f"{x.ram_gb:.4f} × {m.beta[1]:.6f} = {products[1]:+.4f} от ОЗУ. "
     f"Сумма остальных вкладов {products[2:].sum():+.4f}. "
     f"Итого **{products.sum():.4f}**, или **{rub(np.exp(products.sum()))} руб.** "
     f"Остаток **{m.z[idx] - products.sum():+.4f}** лог-ед.")
figure(plots.predictions(r))
""", "actual_vs_predicted")

section("""
Точки теста группируются вдоль диагонали. Величина ошибки оценивается по всему тесту в п. 8. [Прогнозы](output/predictions.csv)
""")

section(r"""
## 4. Дисперсия ошибки измерения

Используем формулу для дополнительной выборки (ML_3, слайд 2). Для каждой точки берём тот же отклик, что и в уравнении регрессии. Находим среднее по $n_0$ ближайшим обучающим конфигурациям и сумму квадратов отклонений:

$$
\bar z_0=\frac{1}{n_0}\sum_{i\in Extra} z_i,\quad
S_0^2=\frac{\sum_{i\in Extra}(z_i-\bar z_0)^2}{n_0-1},\quad f_0=n_0-1.
$$
""")

code("""
a = r.extra_table
table(["ID", "Расстояние", "Медиана, руб.", "Отклик", "Отклонение", "Квадрат"],
      [[i, f"{v.distance:.6f}", rub(v.median_rub), f"{v.z:.5f}", f"{v.deviation:+.5f}",
        f"{v.squared:.8f}"] for i, v in a.iloc[[0, -1]].iterrows()])
text(f"Средний отклик **{a.z.mean():.5f}**. Ближайшая оставшаяся точка обучения имеет расстояние "
     f"**{d.distance.loc[d.train.difference(d.extra)].min():.6f}**. "
     f"$S_0^2$ = {a.squared.sum():.6f} / {r.f0} = **{r.s0:.8f}** лог-ед.², "
     f"$f_0$ = **{len(a)} − 1 = {r.f0}**.")
figure(plots.extra_sampling(r))
figure(plots.replicate_variances(r))
""", "extra_sampling", "replicate_variances")

section(r"""
**Ограничение оценки.** Приближение основано на предположении, что средний отклик в окрестности нуля мало меняется. Факторы у точек различаются, поэтому в $S_0^2$ может входить и разброс систематической части отклика. Это разные конфигурации, точных повторов медианы здесь нет. Поскольку Extra входит в обучение, независимость оценки от коэффициентов и остаточной дисперсии не установлена. В пп. 5–6, 9–10 расчёты по этой шкале условны. [Отклонения](output/extra_s0.csv) · [Итог S₀²](output/s0_summary.csv)

## 5. Дисперсии и ковариации коэффициентов

Из ML_2, слайд 16, и ML_3, слайды 7–9, следует лекционный расчёт:

$$\widehat{\mathrm{Cov}}_0(\widehat b)=S_0^2C,\qquad S^2_{b_j}=S_0^2 C_{jj}.$$

Диагональ — дисперсии, остальные элементы — ковариации. Для сравнения используем остаточный масштаб МНК $S_{\mathrm{ост}}^2C$ (п. 7). Оба расчёта предполагают общую дисперсию ошибок, а у лекционной подстановки дополнительно есть ограничение из п. 4.
""")

code("""
ram = r.lecture_coefficients.loc["ram_gb"]
text(f"Для коэффициента ОЗУ: {r.s0:.8f} × {m.C[1, 1]:.8f} = "
     f"**{ram.variance:.8f}**, стандартная ошибка **{ram.SE:.6f}**. "
     f"На остаточной шкале МНК дисперсия равна **{r.coefficients.at['ram_gb', 'variance']:.8f}**.")
figure(plots.matrix(r.lecture_cov, names, "lecture_coefficient_covariance",
                    "Ковариации коэффициентов при подстановке S₀²", "Ковариация коэффициентов"))
""", "lecture_coefficient_covariance")

section("""
На карте выделяется связь оценок индикаторов GPU с константой. [Лекционная матрица](output/lecture_coefficient_covariance.csv) · [Остаточная матрица](output/coefficient_covariance.csv)
""")

section(r"""
## 6. Дисперсия прогноза и доверительный интервал

Среди всех наблюдаемых конфигураций берём точку с минимальным расстоянием до нуля по кодированным признакам без константы. По ML_3, слайды 12–13, для среднего отклика при фиксированных факторах:

$$
v_*=S_0^2 x_*^TCx_*,\qquad \hat z_*\pm t_{1-\alpha/2,f_0}\sqrt{v_*},\quad \alpha=0{,}05.
$$
""")

code("""
origin = r.lecture_center.iloc[0]
t0 = stats.t.isf(ALPHA / 2, r.f0)
text(f"Для ID {origin.name} расстояние до нуля **{origin.distance:.4f}**. "
     f"Это {SPLIT_NAMES[origin.split].lower()}. Ближайшая точка обучения — ID {d.extra[0]}. "
     f"Дисперсия прогноза = {r.s0:.8f} × {origin.var_mean / r.s0:.6f} = **{origin.var_mean:.6f}**. "
     f"Условный 95%-й интервал: {origin.z_hat:.4f} ± {t0:.4f} × √{origin.var_mean:.6f} "
     f"= **[{origin.mean_lo:.4f}; {origin.mean_hi:.4f}]**. "
     f"Для нового отклика добавляем к дисперсии среднего $S_0^2$ и получаем "
     f"**[{origin.pred_lo:.4f}; {origin.pred_hi:.4f}]**.")
figure(plots.origin_intervals(r))
""", "origin_intervals")

section(r"""
График показывает две оценки интервала для одной конфигурации. При подстановке $S_0^2$ интервал шире. [Интервал по S₀²](output/lecture_origin_interval.csv) · [Интервал МНК](output/origin_interval.csv)

## 7. Остаточная дисперсия

По ML_3, слайд 17, делим сумму квадратов обучающих остатков на $n-p$, где $n$ — число агрегированных откликов, $p$ — число коэффициентов с константой.

$$S_{\mathrm{ост}}^2=\frac{SSE}{n-p},\qquad SSE=\sum_{i\in\mathrm{train}}(z_i-\hat z_i)^2.$$
""")

code("""
text(rf"$S_{{\\mathrm{{ост}}}}^2$ = {m.sse:.6f} / ({m.n} − {m.p}) "
     f"= **{m.s2:.8f}** лог-ед.² при **{m.df}** степенях свободы. "
     "Этот разброс относится к логарифмам медианных цен вокруг регрессии.")
""")

section(r"""
## 8. Коэффициент детерминации

Сравниваем ошибки с разбросом отклика вокруг его среднего в каждой выборке (ML_3, слайды 14–15). Все метрики рассчитаны в пространстве логарифмов.

$$R^2=1-\frac{\sum e_i^2}{\sum(z_i-\bar z)^2},\quad
MSE=\overline{e^2},\quad RMSE=\sqrt{MSE},\quad MAE=\overline{|e|}.$$
""")

code("""
table(["Выборка", "R²", "MSE", "RMSE", "MAE"], [
    [SPLIT_NAMES[name], *(f"{value:.5f}" for value in row[["R2", "MSE", "RMSE", "MAE"]])]
    for name, row in r.metrics.iterrows()
])
figure(plots.metrics(r))
""", "metrics")

section("""
На этом тесте RMSE ниже, а MAE немного выше, чем на обучении. Сохранённый R² ЛР №1 около 0,8324 получен на другом разделении. [Метрики](output/metrics.csv)
""")

section(r"""
## 9. Адекватность по R² и по остаточной дисперсии

В ML_3, слайды 16 и 18, используются два сравнения:

$$
F_{\mathrm{рег}}=\frac{R_{\mathrm{train}}^2/(p-1)}{(1-R_{\mathrm{train}}^2)/(n-p)},\qquad
F_{\mathrm{сравн}}=\frac{S_{\mathrm{ост}}^2}{S_0^2}.
$$

Первое проверяет $H_0:b_1=\dots=b_{p-1}=0$. Второе сравнивает остаточный разброс с ошибкой измерения. Применяем верхние пороги лекции при $\alpha=0{,}05$.
""")

code("""
reg, scale = (r.tests.loc[name] for name in ("F_regression", "F_scale_comparison"))
r2 = r.metrics.at["train", "R2"]
text(rf"$F_{{\\mathrm{{рег}}}}$ = ({r2:.6f}/{m.p - 1}) / ((1 − {r2:.6f})/{m.df}) "
     rf"= **{reg.statistic:.3f}**. $F_{{\\mathrm{{сравн}}}}$ = {m.s2:.8f}/{r.s0:.8f} = **{scale.statistic:.3f}**.")
table(["Проверка", "Степени свободы", "F-порог", "F расчётное"], [
    [name, f"{int(row.df1)}, {int(row.df2)}", f"{row.critical:.3f}", f"{row.statistic:.3f}"]
    for name, row in [("Значимость регрессии", reg), ("Сравнение дисперсий", scale)]
])
figure(plots.hypotheses(r))
""", "hypotheses")

section(r"""
Общий F-тест формально отвергает нулевые наклоны. Отношение дисперсий ниже верхнего порога. Обе оценки используют данные обучения, а $S_0^2$ включает различия между конфигурациями (п. 4). Поэтому порог номинальный и строгого решения об адекватности по этому сравнению нет. [Расчёты критериев](output/hypotheses.csv)

## 10. Значимость коэффициентов и факторов

По ML_3, слайды 8–11, для $H_0:\beta_j=0$ сравниваем $|t_j|$ с двусторонним порогом. По условной лекционной шкале:

$$
t_j=\frac{\hat b_j}{S_0\sqrt{C_{jj}}},\qquad
I_j=\hat b_j\pm t_{1-\alpha/2,f_0}S_0\sqrt{C_{jj}}.
$$

Группы индикаторов дополнительно сравниваем частным F-тестом на остаточной шкале МНК: $F=((SSE_{\rm reduced}-SSE)/q)/S_{\rm ост}^2$, где $q$ — число исключаемых для теста коэффициентов. Для CPU и ОС совместный блок сохраняет общий индикатор Apple.
""")

code("""
text(f"Для ОЗУ: |{ram.beta:.6f}| / {ram.SE:.6f} = **{abs(ram.t):.3f}** "
     f"при пороге **{t0:.3f}**. Условный интервал "
     f"**[{ram.lo:.4f}; {ram.hi:.4f}]** не включает ноль.")
win0 = r.lecture_coefficients.loc["os_Windows 10"]
win = r.coefficients.loc["os_Windows 10"]
text(f"Для Windows 10 интервалы по двум шкалам: **[{win0.lo:.3f}; {win0.hi:.3f}]** "
     f"и **[{win.lo:.3f}; {win.hi:.3f}]**. Такое различие особенно важно для уровня с одной точкой.")
groups = r.factors.loc[["cpu_brand + os", "gpu_type", "category"]]
table(["Блок индикаторов", "Частное F", "Порог", "p"], [
    [label, f"{row.F:.3f}", f"{row.critical:.3f}", f"{row.p:.3g}"]
    for label, row in groups.iterrows()
])
figure(plots.coefficient_intervals(r))
figure(plots.factor_tests(r))
""", "coefficient_intervals", "factor_tests")

section(r"""
При номинальном уровне 5% совместные тесты выделяют категорию и блок CPU/ОС. Для типа GPU порог не превышен. Предпосылки лекционного решения о значимости соблюдены не полностью (пп. 4, 9 и 12), поэтому сохраняем все факторы. [t-тесты по S₀²](output/lecture_coefficients.csv) · [t-тесты МНК](output/coefficients.csv) · [Групповые F-тесты](output/factor_tests.csv)

## 11. Однородность дисперсий

Проверим, меняется ли разброс отклика $z_i=\ln(\operatorname{median}_j y_{ij})$ при удалении от нулевой точки. Упорядочим Extra по $d_i=\sqrt{\sum_{j=1}^{18}x_{ij}^2}$ для кодированных факторов без константы. Первые 30 точек образуют группу 1, остальные 30 — группу 2. Значения $z_i$ на разбиение не влияют.

$$S_k^2=\frac{1}{n_k-1}\sum_{i=1}^{n_k}(z_{ki}-\overline z_k)^2,\qquad f_k=n_k-1.$$

$$H_0:\ \sigma_1^2=\sigma_2^2,\qquad H_1:\ \sigma_1^2\ne\sigma_2^2.$$

Для двусторонней проверки по Фишеру при $\alpha=0{,}05$ ставим большую дисперсию в числитель. Степени свободы берём в порядке числителя и знаменателя.

$$F_{\mathrm{расч}}=\frac{S_{\max}^2}{S_{\min}^2},\qquad F_{\mathrm{кр}}=F_{1-\alpha/2}(f_{\mathrm{числ}},f_{\mathrm{знам}}).$$

[Характеристики групп](output/extra_groups.csv) · [Результаты проверок](output/hypotheses.csv)
""")

code(r"""
table(["Группа Extra", "n", "Мин. d", "Макс. d", "Среднее z", "Дисперсия S²", "Ст. св."], [
    [label, g.n, f"{g.d_min:.5f}", f"{g.d_max:.5f}", f"{g.z_mean:.5f}", f"{g.variance:.6f}", g.df]
    for label, g in zip(["1 · Ближе к нулю", "2 · Дальше от нуля"], r.groups.itertuples())
])
test = r.tests.loc["F_extra"]
if np.isnan(test.statistic):
    text("Обе дисперсии нулевые. Отношение 0/0 и p не определены, критерий Фишера неприменим.")
elif np.isinf(test.statistic):
    text("Одна дисперсия нулевая. В пределе F → ∞ и p → 0. Классическая проверка неприменима.")
else:
    high, low = r.groups.variance.sort_values(ascending=False).items()
    decision = ("отвергаем гипотезу об однородности дисперсий" if test.statistic > test.critical
                else "нет оснований отвергнуть гипотезу об однородности дисперсий")
    text(f"Критерий Фишера для Extra. F = S² группы {high[0]} / S² группы {low[0]} "
         f"= **{test.statistic:.5f}**, критическое значение при ({test.df1:.0f}, {test.df2:.0f}) "
         f"степенях свободы — **{test.critical:.5f}**, двустороннее p = **{test.p_or_upper_bound:.5f}**. "
         f"При α = {ALPHA:.2f} {decision}.")
figure(plots.extra_variances(r))
text("Критерий предполагает нормальность отклика в каждой группе и независимость наблюдений. "
     "На Q–Q графиках крайние точки отклоняются от прямой, особенно в верхнем хвосте второй группы. "
     "Группы не пересекаются, но общие магазины могут влиять на цены разных конфигураций. "
     "Независимость не подтверждена. Вывод условный. Из-за различий факторов сравниваем разброс "
     "отклика в двух областях окрестности нуля. В него входит и вариация между конфигурациями, "
     "поэтому выделить чистую ошибку измерения по этому сравнению нельзя.")
""", "extra_variances")

section(r"""
## 12. Остатки

По ML_3, слайды 20–28, проверяем разброс относительно прогноза, форму распределения и связь с факторами.

$$e_i=z_i-\hat z_i,\qquad
u_i=\frac{e_i}{\sqrt{S_{\mathrm{ост}}^2(1-h_{ii})}},\quad h_{ii}=x_i^TCx_i.$$

$h_{ii}$ — рычаг точки. При $h_{ii}=1$ стандартизированный остаток неопределён, обычный остаток сохраняется.
""")

code("""
e = r.residuals.sort_values("z_hat")
fifths = np.array_split(e.residual.abs().to_numpy(), 5)
text(f"Медиана |остатка| в нижней, средней и верхней пятых прогноза: "
     f"**{np.median(fifths[0]):.3f}**, **{np.median(fifths[2]):.3f}** и "
     f"**{np.median(fifths[4]):.3f}** лог-ед. "
     f"За пределами ±3 лежат **{e.standardized.abs().gt(3).sum()}** стандартизированных остатков. "
     f"Рычаг 1 у **{e.standardized.isna().sum()}** точек редких уровней.")
figure(plots.residuals(r))
figure(plots.residuals_by_factor(r))
""", "residuals", "residuals_by_factor")

section("""
Разброс в середине диапазона меньше, чем на краях. Q–Q график отклоняется от прямой в хвостах. На графиках ОЗУ и класса экрана видны полосы из-за дискретных уровней, а на редких уровнях мало точек. [Остатки и рычаги](output/residuals.csv)
""")

section(r"""
## 13. Выводы в терминах задачи

Уравнение прогнозирует логарифм медианной цены по кодированным факторам. Порядок $x_j$ совпадает с таблицей коэффициентов после константы.
""")

code(r"""
terms = [f"{value:+.6f}x_{{{j}}}" for j, value in enumerate(m.beta[1:], 1)]
lines = [r"\hat z &= " + f"{m.beta[0]:.6f}" + "".join(terms[:4])]
lines.extend(r"&\quad " + "".join(terms[i:i+5]) for i in range(4, len(terms), 5))
text("$$\n" + r"\begin{aligned}" + r"\\".join(lines) + r"\end{aligned}" + "\n$$")
table(["Индексы", "Регрессоры в порядке индексов"], [
    [f"{i + 1}–{min(i + 6, len(names) - 1)}", ", ".join(names[1:][i:i + 6])]
    for i in range(0, len(names) - 1, 6)
])
test_r2 = r.metrics.at["test", "R2"]
text(f"При увеличении ОЗУ на одно обучающее стандартное отклонение ({sd:.2f} ГБ) "
     f"рублёвый прогноз при прочих равных растёт на **{100 * np.expm1(ram.beta):.1f}%** "
     f"по формуле (exp({ram.beta:.6f}) − 1) × 100%. Это прогнозная связь в пассивных данных. "
     f"Модель объясняет **{test_r2:.1%}** разброса логарифмов медианных цен на отложенных конфигурациях.")
""")

section(r"""
На тесте модель полезна для прогноза по учтённым факторам. По критерию общей значимости обнаруживается связь с откликом. В более удалённой группе Extra разброс отклика выше, но при уровне значимости 0,05 нет оснований отвергнуть гипотезу об однородности дисперсий. Для строгой проверки адекватности нужна сопоставимая оценка ошибки измерения. [Полные коэффициенты](output/coefficients.csv)
""")



def export_markdown(notebook):
    blocks = []
    fence = chr(96) * 3
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            blocks.append(cell.source)
            continue
        figures = iter(cell.metadata["figures"])
        for output in cell.outputs:
            if output.output_type == "stream":
                blocks.append(f"{fence}text\n{output.text.rstrip()}\n{fence}")
            elif "image/png" in output.data:
                name = next(figures)
                blocks.append(f"![{name}](output/{name}.png)")
            elif "text/markdown" in output.data:
                blocks.append(output.data["text/markdown"])
            else:
                blocks.append(f"{fence}text\n{output.data['text/plain']}\n{fence}")
        assert next(figures, None) is None
    return "\n\n".join(blocks) + "\n"


def main():
    for index, cell in enumerate(cells, start=1):
        cell.id = f"lab2-{index:02d}"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    execute(notebook, HERE / "report.ipynb")
    # Отдельная карта МНК хранится только в output.
    import matplotlib
    import pandas as pd
    matplotlib.use("Agg")
    import plots
    cov = pd.read_csv(HERE / "output" / "coefficient_covariance.csv", index_col=0)
    plots.matrix(cov.to_numpy(), cov.columns, "coefficient_covariance",
                 "Ковариации коэффициентов на остаточной шкале МНК", "Ковариация коэффициентов")
    launch = HERE / "СММО_ЛР2_отчет_для_запуска.ipynb"
    # Сохраняем развёрнутый текст и поиск проекта в стартовой ячейке этой версии.
    detailed = nb.read(launch, as_version=4)
    assert [(c.id, c.cell_type) for c in detailed.cells] == [(c.id, c.cell_type) for c in cells]
    for i, cell in enumerate(detailed.cells):
        if cell.cell_type == "code" and i != 1:
            cell.source = cells[i].source
            cell.metadata["figures"] = cells[i].metadata["figures"]
    execute(detailed, launch)
    # Обновляем локальную копию экспорта, только если она уже есть.
    export = HERE / (quote("СММО_ЛР2_отчет") + ".ipynb")
    if export.exists():
        nb.write(detailed, export)
        export.with_suffix(".md").write_text(export_markdown(detailed), encoding="utf-8")
        folder = HERE / (export.stem + "_files")
        if folder.is_dir():
            for i, cell in enumerate(detailed.cells):
                for j, out in enumerate(cell.get("outputs", [])):
                    if "image/png" in out.get("data", {}):
                        (folder / f"{export.stem}_{i}_{j}.png").write_bytes(
                            base64.b64decode(out.data["image/png"]))


def execute(notebook, path):
    with tempfile.TemporaryDirectory(prefix="smmo-lab2-") as work:
        NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(HERE)}},
                       record_timing=False).execute(
                           cwd=str(HERE), env={**os.environ, "JUPYTER_RUNTIME_DIR": work,
                                               "IPYTHONDIR": str(Path(work) / "ipython"),
                                               "PYTHONDONTWRITEBYTECODE": "1"},
                       )
    nb.validate(notebook)
    nb.write(notebook, path)
    if path.name != "report.ipynb":
        return
    (HERE / "report.md").write_text(export_markdown(notebook), encoding="utf-8")


if __name__ == "__main__":
    main()



