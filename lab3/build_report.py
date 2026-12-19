"""Пересчёт в новом процессе ядра и локальный HTML без JavaScript и CDN."""
from pathlib import Path
import base64
import html
import io
import os
import re
import sys
import tempfile

import mistune
import nbformat
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent
FILE = ROOT/'report.ipynb'
MARKDOWN = mistune.create_markdown(escape=False, plugins=['table'])
CSS = """
body{margin:auto;max-width:1080px;padding:1.4rem 3%;font:17px/1.53 'Segoe UI',sans-serif;color:#193452}
a{color:#095b95} h2{margin-top:2em;border-top:2px solid #007b71;padding-top:1em}
h3{margin-top:1.6em;color:#007068}img{max-width:100%;height:auto}img.formula{vertical-align:middle}
img.display{display:block;margin:1.2em auto}
pre{font:14px/1.5 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
pre.code{border-left:3px solid #7d97b8;padding:12px;background:#f2f6fa}
table{border-collapse:collapse;font-size:15px;margin:1em auto;font-variant-numeric:tabular-nums}
td,th{padding:.32em .55em;border-bottom:1px solid #dfe8ef}
tr:nth-child(even){background:#f1f6fa}th{background:#e5f1f3}table.dataframe{text-align:right}
.output{text-align:center}.output pre{text-align:left}
@media print{img,tr,h2,h3{break-inside:avoid}h2,h3{break-after:avoid}}
"""


def markdown(source):
    images=[]
    def formula(match):
        expr=match.group()
        block=expr.startswith('$$')
        buf=io.BytesIO()
        math_to_image('$'+expr.strip('$')+'$',buf,format='svg',
                      prop=FontProperties(size=15 if block else 13),color='#193452')
        uri=base64.b64encode(buf.getvalue()).decode()
        css='display' if block else 'formula'
        images.append(f'<img class="{css}" alt="{html.escape(expr)}" src="data:image/svg+xml;base64,{uri}">')
        return f'MATHPLACE{len(images)}END'
    body=MARKDOWN(re.sub(r'\$\$[^\$]+\$\$|\$[^\$\n]+\$',formula,source))
    for j,img in enumerate(images,1):
        body=body.replace(f'MATHPLACE{j}END',img)
    return body


def render(book):
    pages=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>СММО · MACS №65</title>',
           '<style>'+CSS+'</style><body>']
    for cell in book.cells:
        if cell.cell_type=='markdown':
            pages.append(markdown(cell.source))
            continue
        pages.append('<pre class="code">'+html.escape(cell.source)+'</pre>')
        for item in cell.outputs:
            data=item.get('data',{})
            if 'image/png' in data:
                val='<img alt="Рисунок" src="data:image/png;base64,'+data['image/png']+'">'
            elif 'text/html' in data and '<table' in data['text/html']:
                val=data['text/html']
            else:
                val='<pre>'+html.escape(item.get('text',data.get('text/plain','')))+'</pre>'
            pages.append('<div class="output">'+val+'</div>')
    (ROOT/'report.html').write_text('\n'.join(pages+['</body></html>']),encoding='utf-8')


def run():
    book=nbformat.read(FILE,as_version=4)
    if '--html-only' not in sys.argv:
        with tempfile.TemporaryDirectory() as work:
            for name in ['IPYTHONDIR','MPLCONFIGDIR','JUPYTER_RUNTIME_DIR']:
                os.environ[name]=work
            os.environ['PYTHONDONTWRITEBYTECODE']='1'
            km=KernelManager(kernel_name='python3')
            km.kernel_spec.argv=[sys.executable,'-B','-m','ipykernel_launcher','-f','{connection_file}']
            client=NotebookClient(book,km=km,timeout=240,allow_errors=False,record_timing=False)
            client.execute(cwd=str(Path.cwd()),cleanup_kc=True)
        nbformat.validate(book)
        nbformat.write(book,FILE)
    cells=[c for c in book.cells if c.cell_type=='code']
    assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
    assert all(c.outputs and all(o.output_type!='error' for o in c.outputs) for c in cells)
    render(book)
    print(f'Проверено {len(cells)} ячеек кода. HTML сформирован локально.')


if __name__=='__main__':
    run()
