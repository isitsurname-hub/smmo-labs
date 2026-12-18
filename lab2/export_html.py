"""Автономный HTML из выполненной развёрнутой версии ЛР № 2."""
import base64
from functools import lru_cache
import html
import io
import os
from pathlib import Path
import re

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import mistune
import nbformat

HERE = Path(__file__).resolve().parent
MARKDOWN = mistune.create_markdown(plugins=["table"])
CSS = """
body{margin:auto;max-width:1060px;padding:1.4rem 4%;font:17px/1.55 'Segoe UI',sans-serif;color:#193452}
h1,h2,h3{line-height:1.25}h2{border-top:2px solid #087d75;margin-top:2em;padding-top:1em}
h3,summary{color:#087168}a{color:#24578b}summary{cursor:pointer}
details{margin:1em 0}pre{padding:1em;background:#f2f6fa;font:14px/1.5 Consolas,monospace;overflow:auto}
figure{margin:1.5em auto}img{max-width:100%;height:auto;vertical-align:middle}
figure img,.display{display:block;margin:1em auto}.equation{display:table;margin:auto;max-width:100%}
.equation img{display:block;margin:.4em 0}.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:15px;margin:1em auto;font-variant-numeric:tabular-nums}
td,th{padding:.35em .6em;border-bottom:1px solid #dfe8ef}th{background:#e5f1f3}
tr:nth-child(even){background:#f1f6fa}
@media print{details{display:none}figure,tr{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}}
"""


@lru_cache(None)
def formula(expr, block):
    buf = io.BytesIO()
    expr = re.sub(r"\\(le|ne)\b", r"\\\1q", expr)
    expr = expr.replace(r"\overline z", r"\overline{z}")
    math_to_image(f"${expr}$", buf, format="svg", color="#193452",
                  prop=FontProperties(size=14 if block else 12))
    data = base64.b64encode(buf.getvalue()).decode()
    css = "display" if block else "inline"
    return f'<img class="{css}" alt="{html.escape(expr)}" src="data:image/svg+xml;base64,{data}">'


def markdown(source):
    images = []

    def replace(match):
        expr = " ".join(match.group().strip("$").split())
        if expr.startswith(r"\begin{aligned}"):
            lines = expr.removeprefix(r"\begin{aligned}").removesuffix(r"\end{aligned}").split(r"\\")
            rows = "".join(formula(line.replace("&", ""), True) for line in lines)
            images.append(f'<span class="equation">{rows}</span>')
        else:
            images.append(formula(expr, match.group().startswith("$$")))
        return f"FORMULA{len(images)}END"

    body = MARKDOWN(re.sub(r"\$\$[^$]+\$\$|\$[^$\n]+\$", replace, source))
    body = re.sub(r"FORMULA(\d+)END", lambda m: images[int(m[1]) - 1], body)
    return body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def main():
    book = nbformat.read(HERE / "СММО_ЛР2_отчет_для_запуска.ipynb", as_version=4)
    pages = ['<!doctype html><html lang="ru"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>СММО · ЛР № 2 · Проверка статистических гипотез о модели цены ноутбуков</title>',
             f'<style>{CSS}</style></head><body>']
    for cell in book.cells:
        if cell.cell_type == "markdown":
            pages.append(markdown(cell.source))
            continue
        if cell.execution_count is None:
            raise ValueError(f"Сначала выполните ячейку {cell.id}")
        pages.append(f"<details><summary>Код ячейки {cell.execution_count}</summary>"
                     f"<pre>{html.escape(cell.source)}</pre></details>")
        figures = iter(cell.metadata["figures"])
        for out in cell.outputs:
            data = out.get("data", {})
            if "image/png" in data:
                pages.append(f'<figure><img alt="{next(figures)}" src="data:image/png;base64,'
                             f'{data["image/png"]}"></figure>')
            elif "text/markdown" in data:
                pages.append(markdown(data["text/markdown"]))
            else:
                raise ValueError(f"Неожиданный вывод в ячейке {cell.id}")
    pages.append("</body></html>")
    (HERE / "report.html").write_text("\n".join(pages), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    with mpl.rc_context({"svg.hashsalt": "lab2"}):
        main()
