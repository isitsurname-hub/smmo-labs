"""Независимые проверки артефактов. Запуск после пересчёта отчёта."""
import base64
import re
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output'


def read(name):
    return pd.read_csv(OUT/(name+'.csv'),index_col=0)


def silhouette(d,y):
    """Прямое вычисление по определению, без silhouette_samples."""
    ids=np.flatnonzero(y>=0)
    groups={g:np.flatnonzero(y==g) for g in set(y[ids])}
    if not 2<=len(groups)<len(ids):
        return np.nan
    values=[]
    for i in ids:
        own=groups[y[i]]
        if len(own)==1:
            values.append(0.)
            continue
        a=d[i,own].sum()/(len(own)-1)
        b=min(d[i,g].mean() for k,g in groups.items() if k!=y[i])
        values.append((b-a)/max(a,b) if max(a,b)>0 else 0.)
    return np.mean(values)


def verify_runs():
    X=read('X')
    Z=read('Z')
    np.testing.assert_allclose(Z,(X-X.mean())/X.std(ddof=1),atol=1e-12)
    d=read('D_chebyshev').values
    check=np.zeros_like(d)
    for col in X:
        x=X[col].values
        np.maximum(check,np.abs(x[:,None]-x[None,:])/X[col].std(),out=check)
    np.testing.assert_allclose(d,check,atol=1e-12)
    assert [p.name for p in OUT.glob('D_*.csv')]==['D_chebyshev.csv']
    labels=read('assignments').set_index('seed',append=True)
    t=read('runs').reset_index()
    assert len(t)==75 and t.failures.sum()==t.residual.sum()==0
    for a in t.itertuples():
        y=labels.loc[a.config,a.seed].values
        assert np.isclose((y>=0).mean(),a.coverage)
        assert np.isclose(silhouette(d,y),a.sil,equal_nan=True)
        k,sizes=np.unique(y[y>=0],return_counts=True)
        assert len(k)==a.k and max(sizes)==a.largest
    for u in read('stability').reset_index().itertuples():
        a,b=[labels.loc[u.config,i].values for i in [u.a,u.b]]
        subset=(a>=0)&(b>=0)
        assert subset.sum()==u.common and ((a>=0)|(b>=0)).sum()==u.union
        assert np.isclose(u.J,u.common/u.union)
        assert np.isclose(u.ARI,adjusted_rand_score(a[subset],b[subset]))
    sums=t.groupby('config')[['coverage','sil']].median()
    pool=sums[sums.coverage>=sums.coverage.max()-.05]
    assert list(pool.index)==[6,8] and pool.sil.idxmax()==6
    raw=pd.read_csv(ROOT/'data/raw/data_banknote_authentication.txt',header=None)
    np.testing.assert_allclose(raw.iloc[:,:4],X)
    cat=raw.iloc[:,4].to_numpy()
    for seed,row in read('external').iterrows():
        y=labels.loc[6,seed].to_numpy()
        keep=y>=0
        c=pd.crosstab(y,cat)
        if seed==42:
            np.testing.assert_array_equal(y,read('final/objects').label)
            np.testing.assert_array_equal(c,read('uci_counts'))
            np.testing.assert_allclose(c.div(c.sum(axis=1),axis=0),read('uci_shares'))
            assert c.loc[66].tolist()==[5,7] and c.loc[-1].tolist()==[378,317]
        a=c.drop(-1)
        assert (a.min(axis=1)==0).sum()==row.pure and len(a)==row.groups
        assert a.values.sum()==row.covered and a.max(axis=1).sum()==row.majority
        assert np.isclose(row.purity,row.majority/row.covered)
        assert np.isclose(adjusted_rand_score(y[keep],cat[keep]),row.ARI_class)
    np.testing.assert_allclose(sums,read('summary')[['coverage','sil']])


def verify_boxes(folder):
    X=read('X')
    def coords(row,prefix):
        return row[[prefix+'_'+k for k in X.columns]].to_numpy(dtype=float)
    a=read(folder+'/objects')
    S=read(folder+'/scales').S.to_numpy()
    M=read(folder+'/membership')
    M.columns=M.columns.astype(int)
    z=read(folder+'/zones')
    pre=read(folder+'/preliminary')
    active=np.ones(len(X),dtype=bool)
    for i,row in pre.iterrows():
        c=coords(row,'c')
        keep=active & (np.abs(X.values-c)<=S/2).all(axis=1)
        np.testing.assert_array_equal(keep,a.preliminary==i)
        np.testing.assert_allclose(c,X.values[keep].mean(axis=0))
        active[keep]=False
    assert not active.any()
    par=pd.read_csv(OUT/folder/'params.csv').iloc[0]
    candidates=read(folder+'/candidates')
    for i,block in candidates.groupby(level=0):
        c=coords(pre.loc[i],'c')
        for row in block.itertuples():
            width=S+row.q*(par.delta_fraction*S)
            idx=np.flatnonzero((abs(X.values-c)<=width/2).all(axis=1))
            assert row.n==len(idx)
            assert np.isclose(row.V,np.prod(width))
            assert np.isclose(row.rho,len(idx)/np.prod(width),atol=1e-16)
            shift=np.max(abs(X.values[idx].mean(axis=0)-c)/S) if len(idx) else np.nan
            assert np.isclose(shift,row.D,equal_nan=True)
            assert row.valid==(row.n>=par.min_points and shift<=par.stability_tol)
        order=block[block.valid].sort_values(['rho','n','q'],ascending=[False,False,True])
        if order.empty:
            assert i not in z.index
        else:
            assert order.iloc[0].q==z.loc[i,'q']
    for i,row in z.iterrows():
        inside=((X.values>=coords(row,'low'))&(X.values<=coords(row,'high'))).all(axis=1)
        np.testing.assert_array_equal(inside,M[i])
        np.testing.assert_array_equal(X.index[inside],np.fromstring(row.ids,sep=' ',dtype=int))
    for j,row in M.iterrows():
        ids=list(M.columns[row])
        label=min(ids,key=lambda i:(-z.loc[i,'rho'],i),default=-1)
        assert label==a.label[j] and len(ids)==a['count'][j]
    print(folder,len(pre),'областей,',len(candidates),'кандидатов,',len(z),'зон')


def verify_notebook():
    n=nbformat.read(ROOT/'report.ipynb',4)
    nbformat.validate(n)
    code=[c for c in n.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    outputs=[o for c in code for o in c.outputs]
    assert all(c.outputs for c in code)
    assert not any(o.output_type=='error' or o.get('name')=='stderr' for o in outputs)
    imgs={base64.b64decode(o.data['image/png']) for o in outputs if 'image/png' in o.get('data',{})}
    assert imgs=={p.read_bytes() for p in [ROOT/'assets/mandel_65.png',*OUT.glob('figures/*.png')]}
    site=(ROOT/'report.html').read_text(encoding='utf8')
    assert 'Traceback' not in site and '<script' not in site and 'MATHPLACE' not in site
    assert site.count('data:image/png;base64,')==len(imgs)
    for link in re.findall(r'href="([^"]+)"',site):
        if link.startswith('#'):
            assert site.count('id="'+link[1:]+'"')==1,link
        elif not link.startswith('https://'):
            assert (ROOT/link).is_file(),link
    print(len(code),'ячеек,',len(imgs),'рисунков, все локальные ссылки проверены')


if __name__=='__main__':
    verify_notebook()
    verify_runs()
    for folder in ['base','final']:
        verify_boxes(folder)
    print('Проверены 75 силуэтов, 150 сравнений стартов и матрица Чебышёва.')
