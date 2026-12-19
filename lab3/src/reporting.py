"""Небольшие таблицы и проверки, вынесенные из основного рассказа."""
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display
from . import data as dt
from sklearn.metrics import adjusted_rand_score


def show(path):
    display(Image(filename=str(path), width=1020))


def table(frame, digits=3, index=True):
    display(HTML(frame.to_html(index=index, border=0, na_rep='н/о',
                              float_format=lambda x:f'{x:.{digits}f}')))


def run_table(runs):
    t = pd.DataFrame({key:v.row for key,v in runs.items()}).T
    t = t[['preliminary','zones','k','coverage','overlap','outside','largest','failures','sil']]
    t.columns = ['I','Зон','Групп','Покрытие','Пересечения','Вне','Макс.','Сбоев','Силуэт']
    for k in ['I','Зон','Групп','Макс.','Сбоев']:
        t[k]=t[k].astype(int)
    return t


def aggregate(s):
    view=s[['gamma','step_fraction','min_points','stability_tol','delta_fraction','valid','k']].copy()
    view.columns=['γ','Шаг','Мин.','Допуск','Сетка','Валид.','k']
    view['k']=view.k.astype(int)
    for k,title in [('coverage','Охват, %'),('sil','Силуэт')]:
        def cell(r):
            f,d=(100,1) if k=='coverage' else (1,3)
            return f"{f*r[k]:.{d}f} [{f*r[k+'_min']:.{d}f}–{f*r[k+'_max']:.{d}f}]"
        view[title]=s.apply(cell,axis=1)
    view.index.name='№'
    return view


def stability(s):
    out={}
    for k,title in [('common','Общая часть'),('J','Жаккар'),('ARI','ARI')]:
        d=1 if k=='common' else 3
        out[title]=s.apply(lambda r:f"{r[k]:.{d}f} [{r[k+'_min']:.{d}f}–{r[k+'_max']:.{d}f}]",axis=1)
    out['Пар ARI']=s.pairs
    return pd.DataFrame(out)


def compact(raw,ids,features):
    out={}
    for i in ids:
        t=raw.loc[i]
        out[i]={k:f"{t.loc['median',k]:.3f} [{t.loc['Q1',k]:.2f} … {t.loc['Q3',k]:.2f}]"
                for k in features}
    return pd.DataFrame(out).T


def cross(labels,y):
    counts=pd.crosstab(pd.Series(labels,index=y.index,name='ID'),y)
    shares=counts.div(counts.sum(axis=1),axis=0)
    counts.to_csv(dt.OUT/'uci_counts.csv')
    shares.to_csv(dt.OUT/'uci_shares.csv')
    t=counts.astype(str)+' ('+(100*shares).round(1).astype(str)+'%)'
    t.insert(0,'n',counts.sum(axis=1))
    return counts,t.rename(columns={0:'Подлинные',1:'Поддельные'})


def audit(X,Z,D,exp,r,objects):
    for name,v in [('X',X),('Z',Z),('D_chebyshev',D)]:
        a=pd.read_csv(dt.OUT/(name+'.csv'),index_col=0)
        assert a.index.equals(X.index) and list(a.columns)==list(map(str,v.columns))
        np.testing.assert_allclose(a,v,atol=1e-12)
    out=dt.OUT/'final'
    M=pd.read_csv(out/'membership.csv',index_col=0)
    M.columns=M.columns.astype(int)
    pd.testing.assert_frame_equal(M,r.two.M)
    assert M.values.sum()==sum(z['n'] for z in r.two.zones)
    disk=pd.read_csv(out/'objects.csv',index_col=0,keep_default_na=False)
    pd.testing.assert_frame_equal(disk,objects)
    assert np.array_equal(disk.label<0,M.sum(axis=1)==0)
    assert (disk['count']==M.sum(axis=1)).all()
    assert len(pd.read_csv(out/'candidates.csv'))==len(r.one.groups)*len(r.p.grid)
    assert not set(['row_id','class']) & set(X.columns)
    t=pd.read_csv(dt.OUT/'runs.csv')
    pd.testing.assert_frame_equal(t,exp.table,check_exact=False)
    assert not t.duplicated(['config','seed']).any()
    assert len(t)==len(exp.summary)*t.seed.nunique()
    assert np.allclose(t.coverage+t.outside,1)
    counts=pd.read_csv(dt.OUT/'uci_counts.csv',index_col=0)
    np.testing.assert_array_equal(counts.sum(axis=1),disk.label.value_counts().sort_index())
    assert counts.values.sum()==len(X)
    return pd.DataFrame({'Матрицы':[3],'Запуски':[len(t)],'Пары':[len(exp.stability)],
                         'Шаги I':[len(r.one.history)],'Кандидаты II':[len(r.two.log)],
                         'Принадлежности':[M.values.sum()],'Объекты':[len(disk)]})




def external(exp,best,category):
    """Метки подключаются только после фиксации конфигурации."""
    rows=[]
    for seed,row in exp.Y.loc[best].iterrows():
        labels=row.to_numpy()
        keep=labels>=0
        y=category.to_numpy()[keep]
        t=pd.crosstab(labels[keep],y)
        rows.append(dict(seed=seed,groups=len(t),pure=int((t.min(axis=1)==0).sum()),
                         covered=keep.sum(),majority=t.max(axis=1).sum(),
                         purity=t.max(axis=1).sum()/keep.sum(),
                         ARI_class=adjusted_rand_score(y,labels[keep])))
    tab=pd.DataFrame(rows).set_index('seed')
    tab.to_csv(dt.OUT/'external.csv')
    return tab.rename(columns=dict(groups='Групп',pure='Однородных',covered='Покрыто',
                      majority='Ведущий класс',purity='Чистота',ARI_class='ARI с классом'))


def save_experiment(exp):
    for name,t in [('runs',exp.table),('stability',exp.stability),
                   ('summary',exp.summary.reset_index()),('assignments',exp.Y.reset_index())]:
        t.to_csv(dt.OUT/(name+'.csv'),index=False)


def trajectory(trace):
    return pd.DataFrame([dict(t=a['t'],N=a['n'],c=a['c'][1],g=a['g'][1],
                              Δ=a['diff'][1],шаг=a['next'][1]-a['c'][1],
                              максимум=a['ratio'],стоп=a['status']=='ok') for a in trace])
