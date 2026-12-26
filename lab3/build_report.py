"""Пересчёт в новом процессе ядра и локальный HTML без JavaScript и CDN."""
from pathlib import Path
import os
import sys
import tempfile

import mistune
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent
FILE = ROOT/'report.ipynb'
MARKDOWN = mistune.create_markdown(escape=False, plugins=['table'])
CSS = """
body{margin:0 auto;max-width:1150px;padding:28px 4% 66px;font:17px/1.5 "Segoe UI",Arial,sans-serif;color:#182e40}
h1,h2,h3{line-height:1.22;font-weight:600;text-wrap:balance}
h1{font-size:clamp(27px,3.5vw,42px);margin:.2em 0}
body>p{margin:.45em 0;color:#41586a;font-size:19px}
body>p:first-of-type{font-size:16px;letter-spacing:.04em;color:#00675d;font-weight:600}
h2{font-size:clamp(23px,2.4vw,29px);border-top:1px solid #a9bdc9;padding-top:22px;margin:38px 0 12px}
h3{font-size:23px;color:#00675d;margin:30px 0 6px}
@media print{img,figure,tr,.eq,.piece{break-inside:avoid}h2,h3{break-after:avoid}}
"""


def render(book):
    from src.layout import STYLE
    pages=['<!doctype html><html lang="ru"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>ЛР №3. Кластерный анализ изображений банкнот</title>',
           '<style>'+CSS+STYLE+'</style></head><body>']
    for cell in book.cells:
        if cell.cell_type=='markdown':
            pages.append(MARKDOWN(cell.source))
            continue
        for item in cell.outputs:
            if item.output_type!='display_data' or 'text/html' not in item.data:
                raise ValueError(f'Неожиданный вывод в ячейке {cell.execution_count}')
            value=item.data['text/html']
            pages.append(value.removeprefix('<style>'+STYLE+'</style>'))
    (ROOT/'report.html').write_text('\n'.join(pages+['</body></html>']),encoding='utf-8',newline='\n')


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
