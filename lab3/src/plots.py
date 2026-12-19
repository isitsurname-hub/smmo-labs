"""Статические иллюстрации для Jupyter и автономного HTML."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Ellipse
from matplotlib.lines import Line2D
from .data import OUT
from . import macs

BLUE, TEAL, ORANGE, INK, GRAY = '#3065a4','#007b71','#c6531c','#193452','#8494a9'
plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.titleweight':'bold',
                     'axes.titlecolor':INK, 'text.color':INK, 'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,
                     'axes.axisbelow':True, 'figure.facecolor':'white'})


def finish(fig, name):
    folder = OUT/'figures'
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(name+'.png')
    fig.savefig(path,dpi=130,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    return path


def panels(n=1,k=1,h=3.5,**kwargs):
    return plt.subplots(n,k,figsize=(11,h),layout='constrained',**kwargs)


def heat(ax,values,cols,rows,title,limit=1,fmt='.2f'):
    ax.grid(False)
    ax.imshow(values,cmap='RdBu',aspect='auto',vmin=-limit,vmax=limit)
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows)
    ax.set_title(title,pad=10)
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=10,
                color='white' if abs(v)>.56*limit else INK)


def distributions(X):
    fig=plt.figure(figsize=(11,4.4),layout='constrained')
    grid=fig.add_gridspec(2,3,width_ratios=[1,1,1.45])
    for i,(col,title) in enumerate(zip(X,['V · Разброс','A · Асимметрия','K · Эксцесс','E · Энтропия'])):
        ax=fig.add_subplot(grid[i//2,i%2])
        ax.hist(X[col],bins=26,color=BLUE,edgecolor='white')
        ax.axvline(X[col].median(),color=ORANGE,ls='--',lw=2)
        ax.set_title(title)
    heat(fig.add_subplot(grid[:,2]),X.corr().values,X.columns,X.columns,'Корреляции Пирсона')
    fig.supylabel('Число образцов')
    return finish(fig,'hist')


def matrices(Z,D,order=None):
    fig,axes=panels(1,3,3.8,width_ratios=[.65,1.35,1])
    idx=np.arange(len(Z)) if order is None else order
    ticks=np.array([0,499,999,len(Z)-1])
    for ax,f,col,title in zip(axes,[Z.values[idx],D.values[np.ix_(idx,idx)]],
                              ['RdBu','viridis'],['Признаки Z','Расстояния D']):
        ax.grid(False)
        im=ax.imshow(f,aspect='auto',cmap=col,interpolation='antialiased',
                     vmin=-3 if col=='RdBu' else 0,vmax=3 if col=='RdBu' else D.values.max())
        ax.set_yticks(ticks,ticks+1)
        if col=='RdBu':
            ax.set_xticks(range(4),Z.columns)
            ax.set_ylabel('Позиция' if order is not None else 'row_id')
        else:
            ax.set_xticks(ticks,ticks+1)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.07,aspect=14,
                     extend='both' if col=='RdBu' else 'neither')
    u=D.values[np.triu_indices(len(Z),1)]
    ax=axes[-1]
    ax.hist(u,bins=48,color=BLUE)
    ax.axvline(np.median(u),color=ORANGE,ls='--',lw=2)
    ax.set(title='Пары без повторов',xlabel=f'Расстояние • медиана {np.median(u):.2f}',ylabel='Число пар')
    return finish(fig,'ordered' if order is not None else 'matrices')


def intervals(t):
    fig,ax=panels(h=2.65)
    ax.errorbar(t.s,t.index,xerr=[t.s-t.L,t.U-t.s],fmt='o',color=BLUE,capsize=5,lw=2,label='s и [L, U]')
    ax.plot(t.U,t.index,'D',color=ORANGE,label='S = U')
    ax.set(xlabel='Исходная шкала каждой оси',ylim=(3.6,-.6))
    ax.legend(loc='lower right',ncols=2)
    return finish(fig,'intervals')


def points(ax,x,c,S,ids,g):
    inside=np.isin(np.arange(len(x)),ids)
    ax.add_patch(Rectangle(c-S/2,*S,fc='#e9f4f4',ec=TEAL,lw=1.8,zorder=0))
    ax.scatter(*x[~inside].T,c=GRAY,s=19,marker='x',label='Вне')
    ax.scatter(*x[inside].T,c=TEAL,s=38,label='Внутри')
    ax.annotate('',g,c,arrowprops=dict(arrowstyle='->',color=INK,lw=2))
    ax.scatter(*c,c=ORANGE,marker='s',edgecolors='white',s=90,label='Центр c',zorder=4)
    ax.scatter(*g,c=INK,marker='*',s=160,label='Среднее g',zorder=5)


def demo(trace,x,S):
    fig,axes=panels(1,4,3.45,sharex=True,sharey=True)
    for ax,j in zip(axes,np.linspace(0,len(trace)-1,4,dtype=int)):
        r=trace[j]
        points(ax,x,r['c'],S,r['ids'],r['g'])
        for i,(u,v) in enumerate(x):
            ax.annotate(str(i+1),(u,v),xytext=(-9,-13) if i==0 else (4,5),textcoords='offset points',fontsize=10)
        ax.set_xlim(-1.16,2.95)
        ax.set_ylim(-1.26,1.51)
        ax.set(title=f"Шаг {j+1}  ·  n = {r['n']}",xlabel=f"c₁ = {r['c'][0]:.2f}",aspect='equal')
    axes[0].set_ylabel('Вторая ось')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=4)
    return finish(fig,'demo')


def trace4(X,trace,S):
    fig,(a,b,c)=panels(1,3,3.85,width_ratios=[1.25,1,1])
    row=trace[0]
    points(a,X.values[:,:2],row['c'][:2],S[:2],row['ids'],row['g'][:2])
    a.set(xlim=(-4,2),ylim=(4,14),xlabel='V',ylabel='A',title='Старт • проекция')
    t=[r['t'] for r in trace]
    b.plot(t,[r['ratio'] for r in trace],'o-',color=BLUE)
    b.axhline(1,ls='--',color=ORANGE)
    b.set(title='Максимум |Δⱼ| / εⱼ',xlabel='Итерация')
    c.plot(t,[r['n'] for r in trace],'s-',color=TEAL)
    c.set(title='Число точек в 4D',xlabel='Итерация')
    fig.legend(*a.get_legend_handles_labels(),loc='outside lower center',ncols=4)
    return finish(fig,'trace')


def search(X,b,gids):
    fig,axes=panels(len(gids),4,6.1,sharex='col',sharey='col')
    for line,gid in zip(axes,gids):
        a=line[0]
        rows=[z for z in b.two.log if z['gid']==gid]
        w=macs.choose(rows,b.p)
        c=rows[0]['c'][:2]
        a.scatter(X.V-c[0],X.A-c[1],s=5,color=GRAY,alpha=.55)
        a.scatter(0,0,c=INK,marker='+',s=90)
        for z in [rows[0],rows[len(rows)//2],rows[-1]]+([w] if w else []):
            width=z['width'][:2]
            a.add_patch(Rectangle(-width/2,*width,fill=False,ec=ORANGE if z is w else BLUE,
                                  ls='-' if z is w else '--',lw=2 if z is w else 1))
        a.set(xlim=(-3,3),ylim=(-6,6),ylabel=f'№{gid}   •   A − c₂',
              title=f"q* = {w['q']}" if w else 'Отклонена')
        for ax,k,title in zip(line[1:],['n','rho','D'],['N(q)','ρ(q)','D(q)']):
            ax.plot([z['q'] for z in rows],[z[k] for z in rows],'-',color=GRAY)
            for z in rows:
                ax.plot(z['q'],z[k],'o' if z['valid'] else 'x',color=TEAL if z['valid'] else GRAY)
            if w:
                ax.axvline(w['q'],color=ORANGE,alpha=.5)
                ax.scatter(w['q'],w[k],s=90,marker='*',color=ORANGE,zorder=4)
            if k!='rho':
                ax.axhline(b.p.min_points if k=='n' else b.p.stability_tol,color=BLUE,ls='--')
            ax.set(xticks=[-5,-3,0,3,5],title=title)
    for ax in axes[-1,1:]:
        ax.set_xlabel('q')
    axes[-1,0].set_xlabel('V − c₁')
    fig.supxlabel('●  допустим     ×  отклонён     ★  максимум среди допустимых     – –  порог на графиках N и D',fontsize=11)
    return finish(fig,'search')


def flow(stage):
    """Два связанных графа с возвратами по попыткам, итерациям, центрам и масштабам."""
    from matplotlib.patches import FancyBboxPatch
    INK='black'
    fig,ax=plt.subplots(figsize=(11,9.4 if stage==1 else 7.1))
    ax.set(xlim=(0,110),ylim=(86 if stage==1 else 70,-8 if stage==1 else 0))
    ax.axis('off')
    def node(x,y,w,h,t,shape='box'):
        if shape=='if':
            obj=Polygon([(x-w/2,y),(x,y-h/2),(x+w/2,y),(x,y+h/2)],fc='white',ec=INK)
        elif shape=='end':
            obj=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0,rounding_size={h/2}',fc='white',ec=INK)
        elif shape=='data':
            obj=Polygon([(x-w/2+2,y-h/2),(x+w/2,y-h/2),(x+w/2-2,y+h/2),(x-w/2,y+h/2)],fc='white',ec=INK)
        elif shape=='link':
            obj=Ellipse((x,y),h,h,fc='white',ec=INK)
        else:
            obj=Rectangle((x-w/2,y-h/2),w,h,fc='white',ec=INK)
        obj.set_linewidth(1.25)
        ax.add_patch(obj)
        ax.text(x,y,t,ha='center',va='center',fontsize=11,color=INK)
    def path(*pts):
        if len(pts)>2:
            ax.plot(*zip(*pts[:-1]),color=INK,lw=1.15)
        ax.annotate('',pts[-1],pts[-2],arrowprops=dict(arrowstyle='-|>',lw=1.2,color=INK,
                                                        shrinkA=0,shrinkB=1))
    def tag(x,y,t):
        ax.text(x,y,t,color=INK,ha='center',va='center',fontsize=10,bbox=dict(fc='white',ec='none',pad=.3))
    def down(x,a,b,t=''):
        path((x,a),(x,b))
        if t: tag(x+2.7,(a+b)/2,t)
    if stage==1:
        node(42,-5,20,5,'Начало','end')
        node(42,3,38,5,'Ввод X и параметров','data')
        down(42,-2.5,.5)
        node(42,11,45,5,'Вычислить S, ε. I ← все, F ← ∅')
        node(42,21,30,9,'I пусто?','if')
        node(42,33,38,10,'Есть старт в I − F?','if')
        node(42,43,42,5,'Выбрать старт. t ← 1, история ∅')
        node(42,52,30,8,'B(c) пусто?','if')
        node(42,60,37,4.5,'Вычислить g, Δ и B(g)')
        node(42,68,43,9,'Шаг мал по всем осям\nи B(g) = B(c)?','if')
        node(42,80,40,9,'Повтор или t ≥ лимит?','if')
        node(86,21,5,5,'1','link')
        node(86,33,32,6,'Отметить остаток I\nнеобработанным')
        node(86,52,32,6,'Записать отказ\nдобавить старт в F')
        node(86,68,34,7,'Сохранить B и c* = g\nI ← I − B, F ← ∅')
        node(10,80,16,7,'Сдвиг c\nt ← t + 1')
        for u,v,t in [(5.5,8.5,''),(13.5,16.5,''),(25.5,28,'нет'),(38,40.5,'да'),
                      (45.5,48,''),(56,57.75,'нет'),(62.25,63.5,''),(72.5,75.5,'нет')]:
            down(42,u,v,t)
        path((57,21),(83.5,21));tag(63,20,'да')
        path((61,33),(70,33));tag(65,32,'нет')
        path((86,30),(86,23.5))
        path((57,52),(70,52));tag(63,51,'да')
        path((70,50),(66,50),(66,39.2),(57,39.2),(57,34.1))
        path((63.5,68),(69,68));tag(66,66.5,'да')
        path((103,68),(108,68),(108,15),(45,15),(45,17.4))
        node(86,80,5,5,'2','link')
        node(86,60,5,5,'2','link')
        path((62,80),(83.5,80));tag(72,79,'да')
        path((86,57.5),(86,55))
        path((22,80),(18,80));tag(20,78,'нет')
        path((10,76.5),(10,52),(27,52))
    else:
        node(39,3,5,5,'1','link')
        node(39,12,35,9,'Остались центры?','if')
        node(39,21,42,5,'Следующий центр, первый q')
        node(39,30,49,7,'На всём X найти B, N, V, ρ\nпри N > 0 найти g и D')
        node(39,41,38,10,'N ≥ минимум\nи D ≤ допуск?','if')
        node(39,51,36,5,'Записать кандидата')
        node(39,60,32,8,'Есть ещё q?','if')
        node(85,41,33,6,'Записать причину\nотклонения')
        node(7,41,11,5,'q ← q+1')
        node(85,60,41,10,'Есть допустимые?','if')
        node(85,51,39,5,'Лучший по ρ, N, затем −q')
        node(85,12,41,7,'Удалить дубли состава\nпостроить M и метки')
        node(85,23,33,5,'Вывод зон, M и меток','data')
        node(85,31,23,5,'Конец','end')
        down(85,25.5,28.5)
        for u,v,t in [(5.5,7.5,''),(16.5,18.5,'да'),(23.5,26.5,''),(33.5,36,''),(46,48.5,'да'),(53.5,56,'')]:
            down(39,u,v,t)
        path((56.5,12),(64.5,12));tag(60,11,'нет')
        down(85,15.5,20.5)
        path((58,41),(68.5,41));tag(63,40,'нет')
        path((68.5,43),(61,43),(61,54.8),(39,54.8),(39,56))
        path((23,60),(7,60),(7,43.5));tag(17,59,'да')
        path((7,38.5),(7,30),(14.5,30))
        path((55,60),(64.5,60));tag(59,59,'нет')
        path((85,55),(85,53.5));tag(88,54.3,'да')
        path((105.5,60),(108,60),(108,68),(1,68),(1,12),(21.5,12));tag(84,67,'нет  •  пропустить центр')
        path((104.5,51),(106.8,51),(106.8,66),(1,66),(1,12),(21.5,12))
    fig.subplots_adjust(0,0,1,1)
    return finish(fig,f'flow{stage}')


def sensitivity(s,configs,levels):
    from dataclasses import replace
    fig,axes=panels(2,5,5,sharey='row')
    lookup={p:i for i,p in configs.items()}
    for j,((k,values),title) in enumerate(zip(levels.items(),['γ','Шаг центра','Мин. N','Допуск D','Шаг сетки'])):
        sub=s.loc[[lookup[replace(configs[0],**{k:v})] for v in values]]
        for ax,col,color in zip(axes[:,j],['coverage','sil'],[BLUE,TEAL]):
            mid=sub[col]
            ax.errorbar(range(3),mid,yerr=[mid-sub[col+'_min'],sub[col+'_max']-mid],
                        fmt='o-',color=color,capsize=5)
            ax.scatter(1,mid.iloc[1],marker='D',s=62,c=ORANGE,zorder=3)
            ax.set_xticks(range(3),[str(v) for v in values])
            ax.margins(x=.18)
        axes[0,j].set_title(title)
    axes[0,0].set_ylabel('Покрытие')
    axes[1,0].set_ylabel('Силуэт')
    fig.supxlabel('Точка — медиана пяти запусков, отрезок — минимум и максимум, ромб — база',fontsize=11)
    return finish(fig,'sensitivity')


def grid(s,base):
    fig,axes=panels(1,2,2.85)
    sub=s[(s.step_fraction==base.step_fraction)&(s.stability_tol==base.stability_tol)&(s.delta_fraction==base.delta_fraction)]
    for ax,k,title in zip(axes,['coverage','sil'],['Медианное покрытие','Медианный силуэт']):
        t=sub.pivot(index='gamma',columns='min_points',values=k)
        heat(ax,t.values,t.columns,t.index,title,.63,'.3f')
        ax.images[0].set_clim(t.values.min()-.012,t.values.max()+.008)
        ax.images[0].set_cmap('Blues')
        for txt,v in zip(ax.texts,t.values.flat):
            txt.set_color('white' if ax.images[0].norm(v)>.55 else INK)
        ax.set(xlabel='Минимум N',ylabel='γ')
    return finish(fig,'grid')


def tradeoff(s,best,cut):
    fig,(a,b)=panels(1,2,3.8)
    for i,r in s.iterrows():
        col,marker=(ORANGE,'D') if i==best else (BLUE,'s') if i==0 else (TEAL,'o')
        for ax,x,y in [(a,'coverage','sil'),(b,'J','ARI')]:
            ax.scatter(r[x],r[y],s=64,color=col,marker=marker)
            if i in (0,best):
                offset = ((-48,-40) if ax is a else (-20,-47)) if i==0 else (30,-32)
                ax.annotate('База' if i==0 else 'Выбор',(r[x],r[y]),xytext=offset,
                            textcoords='offset points',color=col,weight='bold',
                            arrowprops=dict(arrowstyle='->',color=col,lw=1.3,shrinkB=6))
    a.axvline(cut,ls='--',color=GRAY)
    a.set(xlabel='Покрытие',ylabel='Силуэт',title='Отбор по покрытию')
    b.set(xlabel='Жаккар',ylabel='ARI',title='Устойчивость между стартами')
    for ax in (a,b): ax.margins(.17,.24)
    return finish(fig,'tradeoff')


def balance(r):
    fig,axes=panels(1,3,3.2)
    sets=[[g['n'] for g in r.one.groups],[z['n'] for z in r.two.zones],
          np.unique(r.two.labels[r.two.labels>=0],return_counts=True)[1]]
    for ax,v,title,col in zip(axes,sets,['I • области','II • зоны','После назначения'],[BLUE,TEAL,INK]):
        ax.hist(v,bins=np.arange(.5,max(v)+5.5,1 if max(v)<50 else 5),color=col,rwidth=.88)
        ax.set(title=f'{title} ({len(v)})',xlabel='Объектов в группе',ylim=(0,None))
    axes[0].set_ylabel('Число групп')
    return finish(fig,'sizes')


def order_by_zone(r):
    labels=r.two.labels
    return np.lexsort((-r.two.count,np.where(labels<0,len(r.one.groups)+1,labels)))


def palette(r):
    return {i:plt.cm.turbo(.05+.9*j/max(len(r.two.zones)-1,1))
            for j,i in enumerate(r.two.M.columns)}


def membership(r):
    fig,(a,b)=panels(2,1,5.1,sharex=True,height_ratios=[1,4])
    order=order_by_zone(r)
    count=r.two.count[order]
    a.bar(np.arange(len(count)),count,color=np.where(count>1,ORANGE,TEAL),width=1)
    a.set(ylabel='Кратность',yticks=range(count.max()+1),title='Все наблюдения в порядке итоговой группы')
    for j,(i,color) in enumerate(palette(r).items()):
        x=np.flatnonzero(r.two.M[i].values[order])
        b.scatter(x,np.full_like(x,j),color=color,marker='s',s=9)
    b.set_yticks(range(0,len(r.two.zones),2),r.two.M.columns[::2],fontsize=9)
    b.set(ylabel='ID зоны • подписи через одну',xlabel='Позиция после сортировки',xlim=(-1,len(order)))
    b.invert_yaxis()
    b.axvspan((count>0).sum()-.5,len(order),color='#e4e9ef')
    b.text(((count>0).sum()+len(order))/2,len(r.two.zones)/2,'Вне всех зон',ha='center')
    return finish(fig,'membership')


def projection(Z,r):
    from sklearn.decomposition import PCA
    pca=PCA(2,svd_solver='full')
    proj=pca.fit_transform(Z)
    fig,ax=panels(h=6.1)
    y=r.two.labels
    ax.scatter(*proj[y<0].T,c=GRAY,s=14,marker='x',alpha=.45,label='−1')
    for j,(i,color) in enumerate(palette(r).items()):
        ax.scatter(*proj[y==i].T,color=color,s=30,marker=['o','s','^','D','v'][j%5],
                   edgecolors=INK,lw=.4,label=str(i))
    ax.scatter(*proj[r.two.count>1].T,facecolor='none',edgecolor=INK,lw=1,s=103,label='≥ 2 зон')
    titles=[f'ГК {i+1}  •  {v:.1%}' for i,v in enumerate(pca.explained_variance_ratio_)]
    ax.set(xlabel=titles[0],ylabel=titles[1],title='Однозначные группы • кольца отмечают пересечения')
    ax.legend(loc='center left',bbox_to_anchor=(1, .5),ncols=3,fontsize=10,columnspacing=.5,
              title='ID зоны',handletextpad=.2)
    return finish(fig,'projection')


def profile(X,r,z,ids,features):
    fig=plt.figure(figsize=(11,5.4),layout='constrained')
    grid=fig.add_gridspec(3,2,width_ratios=[1.35,1])
    a=fig.add_subplot(grid[:,0])
    heat(a,z.loc[ids].values,z.columns,ids,'Медианы в единицах s',2,'.2f')
    colors=palette(r)
    for label,i in zip(a.get_yticklabels(),ids):
        label.set_color(INK)
        label.set_bbox(dict(edgecolor=colors[i],facecolor='white',linewidth=2,pad=1))
    for j,k in enumerate(features):
        b=fig.add_subplot(grid[j,1])
        artists=b.boxplot([X[k][r.two.labels==i] for i in ids],patch_artist=True,
                           medianprops=dict(color=INK,lw=2),widths=.64,showfliers=False)
        for t,i in enumerate(ids):
            artists['boxes'][t].set_facecolor(colors[i])
            v=X[k][r.two.labels==i]
            b.scatter(np.linspace(t+.82,t+1.18,len(v)),v,color=INK,s=8,zorder=3)
        b.set_xticks(range(1,len(ids)+1),ids)
        b.set_ylabel(k)
        if not j: b.set_title('Исходные значения')
    b.set_xlabel('ID однозначной группы')
    return finish(fig,'profiles')


def overview(r):
    """Баланс областей и строк. Геометрия блоков не кодирует численность."""
    fig,ax=panels(h=2.55)
    ax.set(xlim=(0,110),ylim=(0,26))
    ax.axis('off')
    a,b=r.one,r.two
    for x,label,col in [(10,f'{len(b.labels)} строк\n{len(a.residual)} в остатке I',INK),
                        (37,f'{len(a.groups)} областей\n{len(a.groups)-len(b.winners)} отклонено',BLUE),
                        (65,f'{len(b.zones)} зон\n{b.count.sum()} вхождений',TEAL)]:
        ax.text(x,13,label,ha='center',va='center',color='white',fontsize=12,linespacing=1.45,
                bbox=dict(boxstyle='round,pad=.68',fc=col,ec='none'))
    for i,j in [(20,27),(48,55)]:
        ax.annotate('',(j,13),(i,13),arrowprops=dict(arrowstyle='->',color=INK,lw=1.6))
    for h,v,label,col in [(22,b.count==1,'одна зона',TEAL),(13,b.count>1,'несколько зон',ORANGE),
                          (4,b.count==0,'вне зон',GRAY)]:
        ax.annotate('',(85,h),(76,13),arrowprops=dict(arrowstyle='->',color=col,lw=1.6))
        ax.text(86,h,f'{v.sum()}  •  {label}',ha='left',va='center',color=INK,fontsize=12)
    return finish(fig,'overview')



def classes(counts):
    """Распределение по классам после разрешения пересечений."""
    t=counts.drop(-1)
    groups=[]
    for k in [0,1,2]:
        mask=[t[1]==0,t.min(axis=1)>0,t[0]==0][k]
        groups.extend(t[mask].sum(axis=1).sort_values(ascending=False).index)
    t=t.loc[groups]
    fig,(a,b)=panels(2,1,4.9,height_ratios=[1,2.7])
    colors=[TEAL,ORANGE]
    for j,kind in enumerate(['Подлинные','Поддельные']):
        inside=t[j].sum()
        outside=counts.loc[-1,j]
        q=inside/(inside+outside)
        a.barh(1-j,1,color='#e7edf3',height=.74)
        a.barh(1-j,q,color=colors[j],height=.74)
        a.text(q/2,1-j,f'В зонах  {inside}  ({q:.1%})',color='white',ha='center',va='center',weight='bold')
        a.text((1+q)/2,1-j,f'Вне зон  {outside}',ha='center',va='center')
        b.bar(range(len(t)),t[j],bottom=0 if j==0 else t[0],color=colors[j],width=.8,
              hatch=None if j==0 else '//',edgecolor='white',lw=.3)
    a.grid(False)
    a.set(xlim=(0,1),xticks=[],yticks=[1,0],yticklabels=['Подлинные','Поддельные'])
    b.grid(False,axis='x')
    b.set(xlim=(-.6,len(t)-.4),xticks=range(len(t)),xticklabels=t.index,
          ylabel='Образцов',xlabel='ID однозначной группы')
    b.tick_params(axis='x',labelsize=9)
    for i,row in t[t.min(axis=1)>0].iterrows():
        b.annotate(f'№{i}  •  {row[0]} подлинных, {row[1]} поддельных',
                   xy=(t.index.get_loc(i),row.sum()),xytext=(.47,.88),
                   textcoords='axes fraction',ha='center',arrowprops=dict(arrowstyle='->'))
    return finish(fig,'classes')


def diagnostics(r,scores):
    fig,(a,b)=panels(1,2,2.8)
    vals=np.sort(scores)
    a.fill_between(np.arange(len(vals)),vals,0,color=BLUE)
    a.axhline(vals.mean(),color=ORANGE,ls='--',lw=2)
    a.set(title=f'Средний силуэт {vals.mean():.3f}',xlabel='Ранг среди покрытых',ylabel='Силуэт')
    q=list(r.p.grid)
    freq=[sum(z['q']==j for z in r.two.winners) for j in q]
    b.bar_label(b.bar(q,freq,color=[ORANGE if abs(j)==max(q) else TEAL for j in q]),padding=2)
    b.set(xticks=q,ylim=(0,max(freq)*1.23),xlabel='Выбранный q',title='Число побед на сетке')
    return finish(fig,'diagnostics')
