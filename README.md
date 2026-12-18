# Статистические методы машинного обучения

Откройте каталог `smmo` в PyCharm как один проект. В нём видны обе лабораторные. Интерпретатор проекта — `lab1/.venv/Scripts/python.exe`. Для нового окружения установите зависимости из `lab1/requirements.txt` и `requirements-notebook.txt`. Для повторного выполнения ячеек выберите ядро с этим интерпретатором.

| Работа | Отчёт | Данные и результаты |
|---|---|---|
| ЛР №1. Построение модели | [Код логарифмической модели](lab1/src/modeling.py) · [Сохранённые метрики](lab1/output/target/regression_metrics.csv) | `lab1/data`, `lab1/output/target`, `lab1/output/design` |
| ЛР №2. Проверка гипотез | [report.ipynb](lab2/report.ipynb) · [report.md](lab2/report.md) | `lab2/output` |

В ноутбуке ЛР №2 сохранены результаты выполненных ячеек. Для пересчёта выполните все ячейки сверху вниз. ЛР №2 читает локальный CSV и сверяет кодирование с матрицами ЛР №1. Расчёт выполняется независимо от запуска ЛР №1. Подготовка к защите собрана в [конспекте](DEFENSE.md).

Код ЛР №1 находится в `lab1/src`. Расчёты и графики ЛР №2 находятся в `lab2/analysis.py` и `lab2/plots.py`. Для пересоздания обоих отчётов ЛР №2 в чистом ядре выполните `.\lab1\.venv\Scripts\python.exe -B lab2\build_report.py`. Прежние команды `lab1/main.py` для графиков, нормализации и пробного сравнения по медианам доступны через файл запуска. Для расчётов по ЛР №2 достаточно локальных данных. Ключ Google Sheets для доступа к исходной таблице в репозиторий не входит.

## Экспорт ноутбуков

Из корня проекта в PowerShell выполните:

```powershell
.\lab1\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\lab1\.venv\Scripts\python.exe -m nbconvert --to html lab2/report.ipynb
```

Для Markdown или Python замените `html` на `markdown` или `python`. Для прямого экспорта с `--to pdf` нужны Pandoc и XeLaTeX. [Документация nbconvert](https://nbconvert.readthedocs.io/en/stable/install.html).
