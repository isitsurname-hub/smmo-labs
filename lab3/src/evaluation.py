"""Сравнение без категорий UCI. Повторное использование областей и масштабов."""
from dataclasses import replace, asdict
from itertools import combinations, product
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from . import macs as m
from .data import OUT


def meaningful(y):
    return 2 <= len(np.unique(y)) < len(y)


def silhouettes(d, labels):
    keep = labels != -1
    y = labels[keep]
    if not meaningful(y):
        return np.nan, np.full(len(y), np.nan)
    samples = silhouette_samples(np.asarray(d)[np.ix_(keep, keep)], y, metric='precomputed')
    return samples.mean(), samples


def compare(a, b):
    common = (a >= 0) & (b >= 0)
    n = common.sum()
    union = ((a >= 0) | (b >= 0)).sum()
    u, v = a[common], b[common]
    ari = adjusted_rand_score(u, v) if meaningful(u) and meaningful(v) else np.nan
    return dict(common=n, union=union, J=n/union if union else np.nan, ARI=ari)


def design(base, levels):
    variants = [replace(base, **{k:v}) for k, values in levels.items() for v in values]
    grid = [replace(base, gamma=g, min_points=k)
            for g,k in product(levels['gamma'], levels['min_points'])]
    return dict(enumerate(dict.fromkeys([base, *variants, *grid])))


def run(X, d, p, seed, cache):
    """Время включает затраты на этапы при первом вычислении, даже при повторном использовании."""
    x = X.to_numpy()
    key = (seed, p.gamma, p.step_fraction, p.max_iter)
    if key not in cache:
        start = perf_counter()
        S = scales_cached(X, p, cache)
        one = m.stage1(x, S, p, seed)
        cache[key] = (one, perf_counter()-start)
    one, t1 = cache[key]
    key2 = (*key, p.delta_fraction)
    if key2 not in cache:
        start = perf_counter()
        blocks = [m.candidates(x, g, one.S, p) for g in one.groups]
        cache[key2] = blocks, perf_counter()-start
    blocks, t2 = cache[key2]
    start = perf_counter()
    two = m.stage2(len(x), blocks, p)
    sil, _ = silhouettes(d, two.labels)
    sizes = np.unique(two.labels[two.labels >= 0], return_counts=True)[1]
    row = dict(**asdict(p), seed=seed, q_min=min(p.grid), q_max=max(p.grid),
               preliminary=len(one.groups), zones=len(two.zones), k=len(sizes),
               coverage=np.mean(two.count>0), overlap=np.mean(two.count>1),
               outside=np.mean(two.count==0), largest=sizes.max(initial=0),
               failures=one.failures, residual=len(one.residual), sil=sil,
               seconds=t1+t2+(perf_counter()-start))
    return SimpleNamespace(one=one, two=two, row=row, p=p, seed=seed)


def scales_cached(X, p, cache):
    if p.gamma not in cache:
        cache[p.gamma] = m.scales(X, p).S.to_numpy()
    return cache[p.gamma]


def experiment(X, d, configs, seeds, baseline, initial_cache):
    logs, pairs, assignments, summary = [], [], [], []
    examples = {}
    # Отдельный кэш для каждого seed и набора признаков.
    for seed in seeds:
        cache = {}
        for i,p in configs.items():
            r = baseline if (i,seed)==(0,seeds[0]) else run(X, d, p, seed, cache)
            if (i,seed)==(0,seeds[0]):
                cache.update(initial_cache)
            if seed == seeds[0]:
                examples[i] = r
            logs.append(dict(config=i, **r.row))
            assignments.append(r.two.labels)
    table = pd.DataFrame(logs)
    Y = pd.DataFrame(assignments, index=pd.MultiIndex.from_frame(table[['config','seed']]),
                     columns=X.index)
    for i,p in configs.items():
        for a,b in combinations(seeds, 2):
            pairs.append(dict(config=i, a=a, b=b, **compare(Y.loc[i,a].values, Y.loc[i,b].values)))
    stability = pd.DataFrame(pairs)
    for i,p in configs.items():
        t = table[table.config==i]
        u = stability[stability.config==i]
        row = dict(config=i, **asdict(p), valid=t.sil.count(), pairs=u.ARI.count(),
                   failures=t.failures.sum(), residual=t.residual.sum(),
                   changes=sum(v!=asdict(configs[0])[k] for k,v in asdict(p).items()))
        for name in ['coverage','sil','zones','k','overlap','ARI','J','common']:
            v = (t if name in t else u)[name].dropna()
            row.update({name:v.median(), name+'_min':v.min(), name+'_max':v.max()})
        summary.append(row)
    return SimpleNamespace(table=table, stability=stability, summary=pd.DataFrame(summary).set_index('config'),
                           Y=Y, examples=examples)


def select(summary):
    pool = summary.query('valid >= 4 and failures == 0 and residual == 0')
    if pool.empty:
        return 0, np.nan
    cutoff = pool.coverage.max()-.05
    pool = pool[pool.coverage >= cutoff].sort_index()
    ranked = pool.reset_index().sort_values(['sil','ARI','changes','config'],
                                            ascending=[False,False,True,True], na_position='last')
    return int(ranked.config.iloc[0]), cutoff


def profiles(X, labels):
    groups = X[labels>=0].groupby(labels[labels>=0])
    med = groups.median()
    result = pd.concat([groups.quantile(.25), med, groups.quantile(.75)],
                       keys=['Q1','median','Q3'], names=['stat','gid']).swaplevel().sort_index()
    return result, (med-X.mean())/X.std(ddof=1)


def serialize(rows, cols):
    """Состав и векторы в CSV. В файлах все ссылки на объекты начинаются с 1."""
    out = []
    for r in rows:
        rec = {}
        for k,v in r.items():
            if k == 'ids':
                rec[k] = ' '.join(map(str, v+1))
            elif k == 'start':
                rec[k] = v+1
            elif isinstance(v, np.ndarray):
                rec.update({k+'_'+col:num for col,num in zip(cols,v)})
            elif v is not None:
                rec[k] = v
        out.append(rec)
    return pd.DataFrame(out)


def export(X, r, name):
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    one,two = r.one,r.two
    pd.DataFrame([r.row]).to_csv(folder/'params.csv', index=False)
    m.scales(X,r.p).to_csv(folder/'scales.csv')
    for file,rows in [('history',one.history), ('preliminary',one.groups),
                      ('candidates',two.log), ('zones',two.zones)]:
        if file in ('preliminary','zones'):
            rows = [dict(**a, low=a['c']-a.get('width',one.S)/2,
                         high=a['c']+a.get('width',one.S)/2) for a in rows]
        serialize(rows,X.columns).to_csv(folder/(file+'.csv'), index=False)
    M = two.M
    M.to_csv(folder/'membership.csv')
    lists = [' '.join(map(str,M.columns[mask])) for mask in M.to_numpy(dtype=bool)]
    objects = pd.DataFrame(dict(preliminary=one.labels, unprocessed=one.labels<0, zones=lists,
                                count=two.count, label=two.labels), index=X.index)
    objects.to_csv(folder/'objects.csv')
    raw,z = profiles(X,two.labels)
    raw.to_csv(folder/'profiles.csv')
    z.to_csv(folder/'profiles_z.csv')
    return objects
