"""Общие для ноутбука и HTML блоки отчёта. Все изображения встроены."""
import base64
import io
import html
import re
from functools import lru_cache
from pathlib import Path
from IPython.display import HTML, display
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from matplotlib import rc_context

STYLE = """
.macs{font:17px/1.53 "Segoe UI",Arial,sans-serif;color:#182e40;background:white;
      text-align:left;font-variant-numeric:tabular-nums;container-type:inline-size;padding:2px 0}
.macs p{margin:10px 0}.macs b,.macs a{color:#00675d}
.macs .row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px 32px;
           align-items:center;margin:12px 0}
.macs .three{grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.macs .flow{grid-template-columns:minmax(0,4fr) minmax(0,5fr)}
.macs .row>div{min-width:0}.macs .top{align-items:start}
.macs .wrap{overflow-x:auto;margin:12px 0}
.macs table{border-spacing:0;border-collapse:collapse;font-size:15px;width:100%;color:inherit;margin:0}
.macs td,.macs th{padding:6px 9px;text-align:right;border:0;border-bottom:1px solid #d7e0e6;white-space:nowrap}
.macs th{background:#eaf1f4;color:#203f54;font-weight:600}
.macs tr{background:white}.macs tr.pick td{background:#dcf3ed;color:#005b50;font-weight:650}
.macs td:first-child,.macs th:first-child,.macs .left td,.macs .left th{text-align:left;white-space:normal}
.macs .small td,.macs .small th{font-size:14px;padding:5px 6px}
.macs figure,.macs .eq,.macs .piece{margin:14px auto;text-align:center}
.macs figcaption{text-align:center;font:15px/1.45 "Segoe UI",Arial,sans-serif;color:#41586a;margin-top:6px}
.macs img{margin:auto;display:block;max-width:100%;height:auto}
.macs .piece{display:flex;align-items:center;justify-content:center;gap:6px}
.macs .piece .eq{margin:6px 0}.macs .piece .eq img{margin-left:0}
.macs .brace{font:68px/1 "Times New Roman",serif;transform:scaleX(.68)}
.macs .numbers{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:auto}
.macs .numbers div{border-top:1px solid #b7c9d1;padding:9px 0;font-size:16px}
.macs strong{display:block;font-size:31px;line-height:1.25;color:#00675d;font-weight:600}
@container (max-width:940px){.macs .flow{grid-template-columns:1fr}.macs .three{gap:6px}}
@container (max-width:760px){.macs .row{grid-template-columns:1fr;gap:4px}.macs .small td,.macs .small th{padding:4px}}
"""


def show(*blocks):
    display(HTML('<style>'+STYLE+'</style><div class="macs">'+''.join(blocks)+'</div>'))


def row(*cells, style=''):
    cls = 'three' if len(cells) == 3 else ''
    return f'<div class="row {cls} {style}">'+''.join(f'<div>{v}</div>' for v in cells)+'</div>'


def p(text):
    return f'<p>{text}</p>'


def num(v, digits=2):
    return f'{v:.{digits}f}'.replace('.', ',').replace('-', '−')


def pct(v, digits=2):
    return num(100*v, digits)+'%'


def table(head, rows, style='', pick=None):
    buf = [f'<div class="wrap"><table class="{style}"><thead><tr>']
    buf.extend(f'<th>{h}</th>' for h in head)
    buf.append('</tr></thead><tbody>')
    for i, values in enumerate(rows):
        buf.append('<tr class="pick">' if i == pick else '<tr>')
        buf.extend(f'<td>{v}</td>' for v in values)
        buf.append('</tr>')
    return ''.join(buf)+'</tbody></table></div>'


def matrix(df, name, digits=3):
    return table([name, *df.columns],
                 [[i, *[num(v,digits) for v in values]] for i,values in df.iterrows()], 'small')


def image(data, alt, width, mime='svg+xml'):
    encoded = base64.b64encode(data).decode('ascii')
    return (f'<img src="data:image/{mime};base64,{encoded}" alt="{html.escape(alt)}"'
            f' style="width:{width}">')


def fig(file, alt, caption='', width='100%'):
    file = Path(file)
    tag = image(file.read_bytes(), alt, width, 'png' if file.suffix=='.png' else 'svg+xml')
    note = f'<figcaption>{caption}</figcaption>' if caption else ''
    return f'<figure>{tag}{note}</figure>'


@lru_cache(None)
def eq(tex):
    buf = io.BytesIO()
    with rc_context({'svg.hashsalt':'macs', 'mathtext.fontset':'dejavuserif'}):
        math_to_image('$'+tex+'$', buf, format='svg', prop=FontProperties(size=16), color='#162d40')
    data = re.sub(rb'<metadata>.*?</metadata>', b'', buf.getvalue(), flags=re.S)
    return '<div class="eq">'+image(data, tex, 'auto')+'</div>'


def cases(left, *lines):
    size = 33*len(lines)
    return ('<div class="piece">'+eq(left)+f'<span class="brace" style="font-size:{size}px">'+'{</span>'
            +'<div>'+''.join(map(eq,lines))+'</div></div>')


def indicators(items):
    return '<div class="numbers">'+''.join(f'<div><strong>{v}</strong>{k}</div>' for v,k in items)+'</div>'
