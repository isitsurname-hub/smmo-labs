"""Графики для отчёта по фактическим матрицам и назначениям MACS."""
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.decomposition import PCA

from .data import OUT
from .layout import num, pct

BLUE, TEAL, ORANGE, INK, GRAY = '#296495','#007c73','#bf4b16','#162f44','#a7b5c2'
plt.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.titleweight':'normal',
                     'axes.titlecolor':INK, 'text.color':INK, 'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,
                     'axes.axisbelow':True, 'figure.facecolor':'white'})


def finish(fig, name):
    folder = OUT/'figures'
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(name+'.png')
    fig.savefig(path,dpi=165,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
    return path


def distributions(X):
    fig=plt.figure(figsize=(11,4.55),layout='constrained')
    grid=fig.add_gridspec(2,3,width_ratios=[1,1,1.33],wspace=.045)
    for i,col in enumerate(X):
        ax=fig.add_subplot(grid[i//2,i%2])
        ax.hist(X[col],bins=26,color=BLUE,edgecolor='white')
        ax.set_title(col)
        if i%2==0:
            ax.set_ylabel('Число объектов')
    ax=fig.add_subplot(grid[:,2])
    ax.grid(False)
    c=X.corr().to_numpy()
    ax.imshow(c,cmap='RdBu',vmin=-1,vmax=1)
    ax.set(xticks=range(4),xticklabels=X.columns,yticks=range(4),
           yticklabels=X.columns,title='Корреляции Пирсона')
    for (i,j),v in np.ndenumerate(c):
        ax.text(j,i,num(v),ha='center',va='center',color='white' if abs(v)>.56 else INK)
    return finish(fig,'hist')


def matrices(Z,D,order=None):
    ordered=order is not None
    if ordered:
        assert np.array_equal(np.sort(order), np.arange(len(D)))
        fig,ax=plt.subplots(figsize=(5.9,5.3),layout='constrained')
        series=[(ax,D.values[np.ix_(order,order)],False)]
    else:
        fig,(a,b)=plt.subplots(1,2,figsize=(11,5.55),layout='constrained',gridspec_kw={'wspace':.09})
        series=[(a,Z.values,True),(b,D.values,False)]
    ticks=np.array([0,249,499,749,999,len(D)-1])
    for ax,values,is_z in series:
        ax.grid(False)
        label='Позиция после сортировки' if ordered else 'Номер объекта'
        ceiling=np.abs(values).max()
        limits=(-ceiling,ceiling) if is_z else (0,ceiling)
        im=ax.imshow(values,cmap='RdBu' if is_z else 'viridis',aspect='auto' if is_z else 'equal',
                     interpolation='nearest' if is_z else 'antialiased',vmin=limits[0],vmax=limits[1])
        ax.set_yticks(ticks,ticks+1)
        ax.set_ylabel(label)
        if is_z:
            ax.set_xticks(range(len(Z.columns)),Z.columns)
            ax.vlines(np.arange(.5,Z.shape[1]-1),-.5,len(Z)-.5,colors=INK,lw=1.2)
            ax.set_title('Матрица объект — признак (Z)',pad=11)
        else:
            ax.set_xticks(ticks,ticks+1)
            ax.set_xlabel(label)
            ax.set_title('Расстояния по кластерам (D)' if ordered else 'Матрица расстояний (D)',pad=11)
        for spine in ax.spines.values():
            spine.set(visible=True,linewidth=1.3,color=INK)
        np.testing.assert_allclose(ax.get_xlim(),[-.5,values.shape[1]-.5])
        np.testing.assert_allclose(ax.get_ylim(),[len(values)-.5,-.5])
        assert im.get_clim()==limits
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.04,aspect=27)
    return finish(fig,'ordered' if ordered else 'matrices')


def variation(s,configs,key):
    ids=[i for i,v in configs.items() if v==replace(configs[0],**{key:getattr(v,key)})]
    return s.loc[ids].sort_values(key)


def sensitivity(s,configs,levels):
    fig,axes=plt.subplots(2,5,figsize=(12,4.7),sharey='row',layout='constrained')
    for j,(key,title) in enumerate(zip(levels,['γ', 'f', r'$N_{\min}$', 'τ','d'])):
        sub=variation(s,configs,key)
        assert list(sub[key])==levels[key]
        for ax,col,color in zip(axes[:,j],['coverage','sil'],[BLUE,TEAL]):
            mid=sub[col]
            ax.errorbar(range(len(sub)),mid,yerr=[mid-sub[col+'_min'],sub[col+'_max']-mid],
                        fmt='o-',color=color,capsize=5)
            ax.scatter(sub.index.get_loc(0),mid.loc[0],marker='D',s=60,c=ORANGE,zorder=3)
            ax.set_xticks(range(len(sub)),[num(v,0 if key=='min_points' else 2) for v in sub[key]])
            ax.tick_params(labelsize=10)
            ax.margins(x=.18)
        axes[0,j].set_title(title)
    axes[0,0].yaxis.set_major_formatter(FuncFormatter(lambda v,_:pct(v,0)))
    axes[1,0].yaxis.set_major_formatter(FuncFormatter(lambda v,_:num(v)))
    axes[0,0].set_ylabel('Покрытие')
    axes[1,0].set_ylabel('Силуэт')
    return finish(fig,'sensitivity')


def tradeoff(s,best,cut):
    fig,ax=plt.subplots(figsize=(6.4,4.3),layout='constrained')
    ax.axvline(100*cut,ls='--',lw=1.5,color=INK)
    ax.text(100*cut+.2,.035,pct(cut),transform=ax.get_xaxis_transform(),ha='left')
    for i,r in s.iterrows():
        color=ORANGE if i==best else BLUE
        ax.scatter(100*r.coverage,r.sil,s=85 if i==best else 28,marker='D' if i==best else 'o',color=color,edgecolors='white',linewidth=.55)
        if i==best or r.coverage>=cut:
            ax.annotate(f'№{i}',(100*r.coverage,r.sil),xytext=(10,4) if i==best else (-34,4),
                        textcoords='offset points',color=color,weight='bold')
    ax.margins(.07,.10)
    ax.set(xlabel='Медианное покрытие, %',ylabel='Медианный силуэт')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:num(v)))
    return finish(fig,'tradeoff')


def order_by_zone(r):
    labels=r.two.labels
    return np.lexsort((-r.two.count,np.where(labels<0,len(r.one.groups)+1,labels)))


def palette(r):
    return {i:plt.cm.turbo(.05+.9*j/max(len(r.two.zones)-1,1))
            for j,i in enumerate(r.two.M.columns)}


def membership(r):
    n=r.two.count
    counts=[sum(n==1),sum(n>1),sum(n==0)]
    fig,ax=plt.subplots(figsize=(10.7,1.15),layout='constrained')
    ax.set(xlim=(0,len(n)),ylim=(0,1))
    ax.axis('off')
    left=0
    for x,count,label,color in zip([1/6,.5,5/6],counts,['Одна зона','Несколько зон','Вне зон'],[TEAL,ORANGE,GRAY]):
        ax.barh(.83,count,.28,left=left,color=color)
        ax.text(x,.49,label,ha='center',va='center',transform=ax.transAxes)
        ax.text(x,.18,f'{count}  ({pct(count/len(n))})',weight='bold',ha='center',va='center',
                color=color if color!=GRAY else INK,transform=ax.transAxes)
        left+=count
    return finish(fig,'membership')


def projection(Z,r):
    pca=PCA(2,svd_solver='full')
    proj=pca.fit_transform(Z)
    fig,ax=plt.subplots(figsize=(11,5.6),layout='constrained')
    y=r.two.labels
    ax.scatter(*proj[y<0].T,c=GRAY,s=14,alpha=.60,label='Вне')
    for j,(i,color) in enumerate(palette(r).items()):
        ax.scatter(*proj[y==i].T,color=color,s=28,marker=['o','s','^','D','v'][j%5],
                   edgecolors=INK,lw=.4,label=str(i))
    ax.scatter(*proj[r.two.count>1].T,facecolor='none',edgecolor=INK,lw=1.35,s=125,label='≥ 2 зон')
    titles=[f'Главная компонента {i+1} ({pct(v,1)})' for i,v in enumerate(pca.explained_variance_ratio_)]
    ax.set(xlabel=titles[0],ylabel=titles[1])
    ax.legend(loc='center left',bbox_to_anchor=(1,.5),ncols=3,fontsize=10,columnspacing=.5,
              title='Номер кластера',handletextpad=.2,frameon=False)
    return finish(fig,'projection')


def sizes(r):
    ids,counts=np.unique(r.two.labels[r.two.labels>=0],return_counts=True)
    idx=np.argsort(-counts,kind='stable')
    fig,ax=plt.subplots(figsize=(11.7,3.25),layout='constrained')
    ax.bar(range(len(ids)),counts[idx],color=[palette(r)[i] for i in ids[idx]])
    ax.set_xticks(range(len(ids)),ids[idx],fontsize=9,rotation=90)
    ax.set(xlabel='Номер кластера',ylabel='Число объектов',xmargin=.01)
    ax.grid(axis='x',visible=False)
    return finish(fig,'sizes')


def composition(groups):
    values=[sum(groups[1]==0),sum(groups[0]==0),sum(groups.min(axis=1)>0)]
    fig,ax=plt.subplots(figsize=(5.4,2.6),layout='constrained')
    bars=ax.barh(['Только подлинные','Только поддельные','Смешанные'],values,
                 height=.58,color=[TEAL,BLUE,ORANGE])
    ax.bar_label(bars,padding=5)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
    ax.set(xlabel='Число кластеров',xmargin=.12)
    ax.grid(axis='y',visible=False)
    return finish(fig,'classes')
