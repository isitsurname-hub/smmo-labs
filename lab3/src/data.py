"""Локальная копия UCI 267. Нумерация с единицы только для отчёта."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
RAW = ROOT / 'data/raw/data_banknote_authentication.txt'
SHA = 'd0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9'
FEATURES = ['V', 'A', 'K', 'E']


def read():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA:
        raise ValueError('Изменился исходный файл UCI')
    raw = pd.read_csv(RAW, header=None)
    assert raw.shape == (1372, 5) and raw[4].isin([0,1]).all()
    raw.columns = FEATURES + ['class']
    raw.index = pd.RangeIndex(1, len(raw)+1, name='row_id')
    X = raw[FEATURES].astype(float)
    assert np.isfinite(X).all().all()
    return X, raw['class']


def standardize(X):
    s = X.std(ddof=1)
    if (s <= 0).any() or s.isna().any():
        raise ValueError('Нулевая дисперсия или недостаточно данных')
    return (X-X.mean())/s


def distances(Z):
    """Чебышёв на Z соответствует весам 1/s в исходном пространстве."""
    d = squareform(pdist(Z, metric='chebyshev'))
    assert d.shape == (len(Z),)*2 and np.isfinite(d).all()
    assert (d >= 0).all() and (d.diagonal() == 0).all() and np.array_equal(d, d.T)
    return pd.DataFrame(d, index=Z.index, columns=Z.index)


def save_matrices(X, Z, D):
    OUT.mkdir(exist_ok=True)
    for name, matrix in [('X', X), ('Z', Z), ('D_chebyshev', D)]:
        matrix.to_csv(OUT / (name+'.csv'))
