"""Условные плоские сечения, без экспериментальных наблюдений."""
from html import escape
from .layout import image


def drawing(alt, body, w=400, h=210, width='100%'):
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
    <defs><marker id="a" viewBox="0 0 9 8" refX="9" refY="4" markerWidth="6" markerHeight="6"
    orient="auto-start-reverse"><path d="M0 0L9 4L0 8Z"/></marker></defs>
    <g fill="none" stroke="black" stroke-width="1.6" font-family="Arial, sans-serif"
       text-anchor="middle" font-size="17">{body}</g></svg>"""
    return '<figure>'+image(svg.encode(),alt,width)+'</figure>'


def label(x,y,s):
    return f'<text x="{x}" y="{y}" stroke="none" fill="black">{escape(s)}</text>'


def dot(x,y):
    return f'<circle cx="{x}" cy="{y}" r="3" fill="black"/>'


def arrow(path, both=False):
    start = 'marker-start="url(#a)"' if both else ''
    return f'<path d="{path}" {start} marker-end="url(#a)"/>'


def box(x,y,w,h,dash='none'):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" stroke-dasharray="{dash}"/>'


def unit(kind):
    contour = {'Евклидова':'<circle cx="100" cy="95" r="65"/>',
               'Манхэттенская':'<path d="M35 95L100 30L165 95L100 160Z"/>',
               'Чебышёва':box(35,30,130,130)}
    return drawing(kind+' единичная окрестность',
                   '<g stroke-width="1">'+arrow('M9 95H191')+arrow('M100 183V7')+'</g>'
                   +contour[kind]+dot(100,95)+label(176,115,'1')+label(85,24,'1'),
                   200,190,'165px')


def position():
    return drawing('Перенос без изменения сторон',
                   box(32,71,166,114,'7 5')+box(188,21,166,114)
                   +dot(115,128)+dot(271,78)+arrow('M120 126L265 80')
                   +''.join(dot(*v) for v in [(246,47),(241,96),(293,113),(300,60),(315,87),(262,65),(284,87)]))


def sizes(mark=True):
    return drawing('Изменение сторон при фиксированном центре',
                   box(52,15,296,180,'8 5')+box(98,43,204,124)+box(144,71,112,68,'2 3')
                   +dot(200,105)+label(215,99,'c')+(label(199,36,'q > 0')
                   +label(199,64,'q = 0')+label(200,132,'q < 0') if mark else ''))


def dimensions():
    return drawing('Полные стороны и предельные шаги',
                   box(65,15,270,160)+arrow('M65 202H335',True)+arrow('M40 15V175',True)
                   +'<path stroke-width="1" d="M65 180V210M335 180V210M60 15H32M60 175H32"/>'
                   +label(200,196,'S₁')+label(18,100,'S₂')+dot(200,95)+label(185,113,'c')
                   +arrow('M200 95h27')+arrow('M200 95v-16')+label(242,100,'ε₁')+label(200,68,'ε₂'),
                   h=216)


def move():
    return drawing('Ограниченный сдвиг центра к центру тяжести',
                   box(52,79,240,136,'7 5')+box(81,62,240,136)
                   +arrow('M52 240H292',True)+arrow('M27 79V215',True)
                   +'<path stroke-width="1" d="M52 220V247M292 220V247M47 79H22M47 215H22"/>'
                   +label(172,235,'S₁')+label(12,152,'S₂')
                   +dot(172,147)+label(161,166,'c')+dot(201,130)+label(213,151,'c′')
                   +dot(264,94)+label(278,100,'g')+arrow('M176 145L197 132')
                   +'<path d="M200 131L260 96" stroke-dasharray="3 4"/>',h=255)


def zones(coverage=False):
    words = ('Покрытие','Пересечение','Вне зон') if coverage else ('Одна зона','Несколько зон','Вне зон')
    if coverage:
        body = ('<defs><pattern id="h" width="8" height="8" patternUnits="userSpaceOnUse">'
                '<path d="M0 8L8 0" stroke-width=".6"/></pattern></defs>'
                '<path d="M16 14H218V46H307V149H116V117H16Z" fill="url(#h)"/>'
                '<path d="M116 46H218V117H116Z" fill="url(#h)" transform="translate(334 0) scale(-1 1)"/>')
    else:
        body = ''
    body += box(16,14,202,103)+box(116,46,191,103)
    for x,y,word in zip([56,183,357],[68,82,105],words):
        body += dot(x,y)+f'<path d="M{x} {y+6}V167" stroke-width="1"/>'+label(x,189,word)
    return drawing('Покрытие и пересечение зон',body,408,205)


def silhouette():
    own = [(44,82),(123,53),(97,146)]
    near = [(310,51),(286,115),(357,101)]
    return drawing('Средние расстояния до своей и соседней группы',
                   '<ellipse cx="86" cy="95" rx="75" ry="79"/><ellipse cx="320" cy="87" rx="67" ry="70"/>'
                   +''.join(f'<path d="M84 95L{x} {y}"/>' for x,y in own)
                   +'<g stroke-dasharray="5 4">'+''.join(f'<path d="M84 95L{x} {y}"/>' for x,y in near)+'</g>'
                   +''.join(dot(*pt) for pt in own+near)+dot(84,95)+label(71,118,'i')
                   +label(77,53,'a(i)')+label(205,60,'b(i)')+label(86,197,'Своя группа')
                   +label(318,197,'Ближайшая группа'))
