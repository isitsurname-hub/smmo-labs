"""Независимые проверки артефактов. Запуск после пересчёта отчёта."""
import base64
import re
from xml.etree import ElementTree as ET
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
    summary=read('summary')
    assert set(t.seed)=={42,7,17,73,101} and (t.groupby('config').size()==5).all()
    assert len(summary)==15 and summary.valid.min()>=4
    assert len(read('stability'))==150
    assert np.isclose(summary.coverage.max()-.05,.559329,atol=1e-6)
    final=read('final/objects')
    assert [(final['count']==1).sum(),(final['count']>1).sum(),(final['count']==0).sum()]==[669,8,695]
    order=read('order').index
    assert order.sort_values().equals(X.index)
    ordered=final.loc[order,'label']
    assert ordered.iloc[:677].min()>=0 and ordered.iloc[:677].is_monotonic_increasing
    assert (ordered.iloc[677:]==-1).all()
    zones=read('final/zones')
    assert len(zones)==43 and (zones.q.abs()==5).sum()==15
    assert np.isclose(sums.loc[6,'coverage'],.564869,atol=1e-6)
    assert np.isclose(t.query('config==6 and seed==42').sil.item(),.501151229282413)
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
            assert (c.drop(-1).max(axis=1).sum(),row.covered)==(672,677)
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
    assert all(o.output_type=='display_data' and 'text/html' in o.data for o in outputs)
    fragments=[o.data['text/html'].split('</style>')[-1] for o in outputs]
    site=(ROOT/'report.html').read_text(encoding='utf8')
    assert not re.search(r'<(?:pre|code|script|nav)\b|Traceback|MATHPLACE|Жаккар|Jaccard',site,re.I)
    assert all(part in site for part in fragments)
    assert re.findall(r'<h2>(\d+)\.',site)==list(map(str,range(1,12)))
    assert re.findall(r'<h3>([\d.]+) ',site)==['6.1.','6.2.','6.3.']
    assert site.count('class="pick"')==1
    images=re.findall(r'<img src="data:image/([^;]+);base64,([^"]+)"',site)
    assert len(images)==site.count('<img') and len(images)>0
    files={'png':[], 'svg+xml':[]}
    for fmt,encoded in images:
        blob=base64.b64decode(encoded,validate=True)
        files[fmt].append(blob)
        if fmt=='svg+xml':
            svg=ET.fromstring(blob)
            assert svg.tag=='{http://www.w3.org/2000/svg}svg' and 'viewBox' in svg.attrib
    # Только рисунки текущего макета. Старые PNG не включаются при экспорте.
    charts='hist matrices sensitivity tradeoff membership projection sizes ordered classes'.split()
    expected=[ROOT/'assets/mandel_65.png',*[OUT/'figures'/(x+'.png') for x in charts]]
    assert len(files['png'])==len(expected)
    assert set(files['png'])=={f.read_bytes() for f in expected}
    for i in [1,2]:
        flow=(ROOT/'assets'/f'flow{i}.svg').read_bytes()
        assert files['svg+xml'].count(flow)==1
        g=ET.fromstring(flow)
        texts=[v.text for v in g.findall('.//{*}text')]
        assert texts[:3]==['1','2','3']
        assert texts.count('Да')==texts.count('Нет')==len(g.findall('.//{*}polygon'))
        # Метки совпадают с центрами блоков. У первой рамки нет координат.
        centers=set()
        for block in g.findall('.//{*}rect')[1:]:
            centers.add(tuple(float(block.get(k))+float(block.get(d))/2
                              for k,d in [('x','width'),('y','height')]))
        for block in g.findall('.//{*}ellipse'):
            centers.add((float(block.get('cx')),float(block.get('cy'))))
        for block in g.findall('.//{*}polygon'):
            points=np.array([list(map(float,pt.split(','))) for pt in block.get('points').split()])
            centers.add(tuple(points.mean(axis=0)))
        labels=[v for v in g.findall('.//{*}text') if v.get('x')=='22']
        assert [v.text for v in labels]==list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(labels)])
        np.testing.assert_allclose(sorted({x for x,_ in centers}),[130,350,570])
        np.testing.assert_allclose(sorted({y for _,y in centers}),
                                   [float(v.get('y'))-.34*float(v.get('font-size')) for v in labels])
        assert len(g.findall('.//{*}ellipse'))==2
    assert 'https://archive.ics.uci.edu/dataset/267/banknote+authentication' in site
    for link in re.findall(r'href="([^"]+)"',site):
        if link.startswith('#'):
            assert site.count('id="'+link[1:]+'"')==1,link
        elif not link.startswith('https://'):
            assert (ROOT/link).is_file(),link
    print(len(code),'ячеек,',len(images),'изображений с формулами, все локальные ссылки проверены')


if __name__=='__main__':
    verify_notebook()
    verify_runs()
    for folder in ['base','final']:
        verify_boxes(folder)
    print('Проверены 75 силуэтов, 150 сравнений стартов и матрица Чебышёва.')
