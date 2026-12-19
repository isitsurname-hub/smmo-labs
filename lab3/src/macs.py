"""MACS №65. Внутренние позиции с нуля, устойчивые номера областей с единицы."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import chi2


@dataclass(frozen=True)
class Params:
    gamma: float = .95
    step_fraction: float = .10
    min_points: int = 5
    stability_tol: float = .10
    delta_fraction: float = .10
    max_iter: int = 100

    @property
    def grid(self):
        k = round(.5 / self.delta_fraction)
        if k <= 0 or not np.isclose(k*self.delta_fraction, .5):
            raise ValueError('Шаг должен делить 0.5')
        return range(-k, k+1)


def scales(X, p):
    """Интервал для σ по всей выборке. Константы исключать только явно."""
    nu = len(X)-1
    s = X.std(ddof=1)
    if nu < 1 or not np.isfinite(X).all().all() or (s <= 0).any():
        raise ValueError('Для кубоида нужны конечные непостоянные признаки')
    if not 0 < p.gamma < 1 or p.step_fraction <= 0 or p.delta_fraction <= 0:
        raise ValueError('Проверьте вероятность и шаги')
    a = (1-p.gamma)/2
    L = s*np.sqrt(nu/chi2.ppf(1-a, nu))
    S = s*np.sqrt(nu/chi2.ppf(a, nu))
    return pd.DataFrame(dict(mean=X.mean(), s=s, L=L, U=S, S=S, h=S/2,
                             eps=p.step_fraction*S, delta=p.delta_fraction*S))


def members(x, c, S, A):
    """Позиции из A, удовлетворяющие всем нестрогим неравенствам."""
    return A[np.all(np.abs(x[A]-c) <= S/2, axis=1)]


def shift(c, g, eps):
    """По каждой оси идём к среднему не дальше разрешённого шага."""
    return c + np.clip(g-c, -eps, eps)


def attempt(x, A, c, S, eps, limit):
    """Один старт. При успехе последняя запись содержит окончательный центр next."""
    history, seen = [], set()
    for t in range(1, limit+1):
        ids = members(x, c, S, A)
        row = dict(t=t, c=c, ids=ids, n=len(ids), status='empty', next=c,
                   g=None, diff=None, ratio=np.nan)
        history.append(row)
        if not len(ids):
            break
        g = x[ids].mean(axis=0)
        diff = g-c
        row.update(g=g, diff=diff, ratio=np.max(abs(diff)/eps))
        if (abs(diff)<eps).all() and np.array_equal(members(x, g, S, A), ids):
            row.update(status='ok', next=g)
            break
        state = (tuple(ids), tuple(np.round(c/S, 12)))
        if state in seen or t == limit:
            row.update(status='cycle' if state in seen else 'limit')
            break
        seen.add(state)
        c = shift(c, g, eps)
        row.update(status='move', next=c)
    return history


def stage1(x, S, p, seed):
    if p.max_iter < 1 or np.any(S <= 0):
        raise ValueError('Проверьте лимит и ширины')
    rng = np.random.default_rng(seed)
    A = np.arange(len(x))
    tried, groups, history = set(), [], []
    labels = np.full(len(x), -1)
    failures = serial = 0
    while len(A):
        options = [i for i in A if i not in tried]
        if not options:
            break
        start = int(rng.choice(options))
        serial += 1
        trace = attempt(x, A, x[start], S, p.step_fraction*S, p.max_iter)
        last = trace[-1]
        ok = last['status'] == 'ok'
        gid = len(groups)+1 if ok else -1
        for row in trace:
            row.update(start=start, attempt=serial, gid=gid)
        history.extend(trace)
        if not ok:
            failures += 1
            tried.add(start)
            continue
        ids = last['ids']
        groups.append(dict(gid=gid, c=last['next'], ids=ids, start=start,
                           n=len(ids), steps=len(trace)))
        assert (labels[ids] == -1).all()
        labels[ids] = gid
        A = A[labels[A] < 0]
        tried.clear()
    assert sum(g['n'] for g in groups)+len(A) == len(x)
    return SimpleNamespace(groups=groups, history=history, labels=labels, S=S,
                           residual=A, failures=failures)


def candidates(x, group, S, p):
    """Все масштабы для неподвижного центра на полном X."""
    c = group['c']
    A = np.arange(len(x))
    rows = []
    for q in p.grid:
        width = S + q*(p.delta_fraction*S)
        if np.any(width <= 0):
            raise ValueError('Неположительный размер')
        ids = members(x, c, width, A)
        n, v = len(ids), width.prod()
        g = x[ids].mean(axis=0) if n else None
        d = np.max(abs(g-c)/S) if n else np.nan
        rows.append(dict(gid=group['gid'], q=q, c=c, width=width, ids=ids,
                         n=n, V=v, rho=n/v, g=g, D=d))
    return rows


def choose(rows, p):
    """Максимум плотности с двумя правилами разрешения ничьих."""
    valid = [r for r in rows if r['n'] >= p.min_points and r['D'] <= p.stability_tol]
    return max(valid, key=lambda r: (r['rho'], r['n'], -r['q']), default=None)


def assign(n, winners):
    """Приоритет плотности, затем меньшего ID. Частичные пересечения остаются."""
    unique = {}
    for z in sorted(winners, key=lambda z: (-z['rho'], z['gid'])):
        unique.setdefault(tuple(sorted(z['ids'])), z)
    labels = np.full(n, -1)
    mask = {}
    for z in unique.values():
        idx = z['ids']
        labels[idx[labels[idx] < 0]] = z['gid']
        mask[z['gid']] = np.isin(np.arange(n), idx)
    M = pd.DataFrame(mask, index=pd.RangeIndex(1, n+1, name='row_id'))
    return sorted(unique.values(), key=lambda z: z['gid']), M.sort_index(axis=1), labels


def stage2(n, blocks, p):
    if p.min_points < 1 or p.stability_tol < 0:
        raise ValueError('Неверные пороги')
    winners, log = [], []
    for rows in blocks:
        winner = choose(rows, p)
        if winner is not None:
            winners.append(winner)
        for r in rows:
            reasons = []
            if not r['n']:
                reasons.append('empty')
            else:
                if r['n'] < p.min_points:
                    reasons.append('small')
                if r['D'] > p.stability_tol:
                    reasons.append('drift')
            log.append(dict(**r, reason='+'.join(reasons) or
                            ('selected' if r is winner else 'lower_rank'), valid=not reasons))
    zones, M, labels = assign(n, winners)
    kept = set(M.columns)
    for r in log:
        if r['reason'] == 'selected' and r['gid'] not in kept:
            r['reason'] = 'duplicate'
    return SimpleNamespace(zones=zones, M=M, labels=labels, log=log, winners=winners,
                           count=M.sum(axis=1).to_numpy(dtype=int))
