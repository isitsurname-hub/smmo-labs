import sys
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import macs as m, data as dt, evaluation as ev


class Mechanics(unittest.TestCase):
    def setUp(self):
        self.p = m.Params()
        self.x = np.array([[0.,0.],[1.,1.],[1.,1.01]])
        self.S = np.full(2,2.)
        self.A = np.arange(3)

    def test_closed_and_one_axis(self):
        np.testing.assert_array_equal(m.members(self.x,self.x[0],self.S,self.A),[0,1])

    def test_centroid_and_step(self):
        r=m.attempt(self.x,self.A,self.x[0],self.S,self.S*.1,100)
        np.testing.assert_allclose(r[0]['g'],[.5,.5])
        np.testing.assert_allclose(r[0]['next'],[.2,.2])
        np.testing.assert_allclose(m.shift(np.zeros(2),np.array([-2,.1]),.2),[-.2,.1])
        np.testing.assert_allclose(r[-1]['next'],self.x.mean(axis=0))
        self.assertEqual(r[-1]['status'],'ok')

    def test_recheck_small_move(self):
        x=np.array([[0.],[.2],[1.05]])
        r=m.attempt(x,self.A,x[0],self.S[:1],self.S[:1]*.1,100)
        self.assertLess(r[0]['ratio'],1)
        self.assertEqual(r[0]['status'],'move')
        self.assertEqual(r[1]['n'],3)

    def test_unchanged_large_move_and_strict_threshold(self):
        x=np.array([[0.],[1.]])
        h=m.attempt(x,np.arange(2),x[0],self.S[:1],np.array([.25]),100)
        self.assertEqual([r['status'] for r in h],['move','move','ok'])

    def test_empty(self):
        r=m.attempt(self.x,self.A,np.array([9.,9.]),self.S,.2,1)
        self.assertEqual(r[-1]['status'],'empty')
        rows=m.candidates(self.x,dict(gid=1,c=np.array([9.,9.])),self.S,self.p)
        self.assertTrue(all(v['g'] is None and np.isnan(v['D']) for v in rows))

    def test_constants_duplicates(self):
        f=pd.DataFrame([[0.,1.],[1.,1.]])
        with self.assertRaises(ValueError): m.scales(f,self.p)
        with self.assertRaises(ValueError): dt.standardize(f)
        one=m.stage1(np.zeros((3,2)),self.S,self.p,42)
        self.assertEqual(len(one.groups),1)
        self.assertEqual(one.groups[0]['n'],3)

    def test_exhaustion(self):
        one=m.stage1(self.x[:2],self.S,replace(self.p,max_iter=1),42)
        self.assertEqual(one.failures,2)
        self.assertEqual({r['start'] for r in one.history},{0,1})
        np.testing.assert_array_equal(one.residual,[0,1])

    def test_retry_without_removal(self):
        x=np.array([[0.],[.5],[1.]])
        one=m.stage1(x,self.S[:1],replace(self.p,max_iter=1),42)
        self.assertGreater(one.failures,0)
        np.testing.assert_array_equal(one.groups[0]['ids'],self.A)

    def test_volume_density_base_denominator(self):
        rows=m.candidates(self.x,dict(c=self.x[0],gid=1),self.S,self.p)
        self.assertEqual(len(rows),11)
        self.assertAlmostEqual(rows[-1]['V'],9.)
        self.assertAlmostEqual(rows[-1]['rho'],3/9)
        self.assertAlmostEqual(rows[-1]['D'],self.x.mean(axis=0).max()/2)
        self.assertEqual(rows[5]['n'],2)
        self.assertIsNone(m.choose(rows,self.p))
        t=m.stage2(3,[rows],self.p)
        self.assertEqual(t.M.shape,(3,0))
        np.testing.assert_array_equal(t.labels,[-1]*3)

    def test_choice_and_ties(self):
        rows=[dict(n=n,q=q,rho=v,D=d) for n,q,v,d in
              [(4,-3,9,0),(5,0,2,.1),(6,2,2,0),(6,1,2,0),(10,3,3,.11)]]
        self.assertEqual(m.choose(rows,self.p)['q'],1)
        self.assertEqual(m.choose(rows[:2],self.p)['q'],0)

    def test_overlap_duplicates_and_priority(self):
        z=[dict(gid=k,ids=np.array(v),rho=d) for k,v,d in
           [(6,[0,1],2),(3,[1,0],2),(4,[0,1],1),(7,[1,2],2),(9,[2,3],3)]]
        kept,M,y=m.assign(5,z)
        self.assertEqual(list(M),[3,7,9])
        np.testing.assert_array_equal(y,[3,3,9,9,-1])
        np.testing.assert_array_equal(M.sum(axis=1),[1,2,2,1,0])

    def test_metrics(self):
        d=np.abs(np.arange(4)[:,None]-np.arange(4))
        for y in [[-1]*4, [1,1,-1,-1],[1,2,3,-1]]:
            self.assertTrue(np.isnan(ev.silhouettes(d,np.array(y))[0]))
        v,a=ev.silhouettes(d,np.array([1,1,2,-1]))
        self.assertAlmostEqual(v,1/6)
        self.assertEqual(a[-1],0)
        u=ev.compare(np.array([-1]*4),np.array([-1]*4))
        self.assertTrue(np.isnan(u['J']) and np.isnan(u['ARI']))

    def test_selection(self):
        t=pd.DataFrame(dict(valid=[5,4,5,3],failures=[0]*4,residual=[0]*4,
                            coverage=[.7,.74,.5,.9],sil=[.3,.3,.6,.8],
                            ARI=[.6,.7,.9,.9],changes=[0,1,1,2])).rename_axis('config')
        self.assertEqual(ev.select(t)[0],1)
        t['failures']=1
        self.assertTrue(np.isnan(ev.select(t)[1]))


class Real(unittest.TestCase):
    def test_reproducibility_and_geometry(self):
        X,y=dt.read()
        assert list(X)==dt.FEATURES
        D=dt.distances(dt.standardize(X))
        X2=X.assign(category=y.sample(frac=1,random_state=8).to_numpy())[dt.FEATURES]
        p=m.Params(min_points=10)
        a,b=[ev.run(x,D,p,42,{}) for x in (X,X2)]
        for k in a.row:
            if k!='seconds': self.assertEqual(a.row[k],b.row[k])
        pd.testing.assert_frame_equal(a.two.M,b.two.M)
        for key in ['one','two']:
            np.testing.assert_array_equal(getattr(a,key).labels,getattr(b,key).labels)
        for v in ['history','groups']:
            pd.testing.assert_frame_equal(ev.serialize(getattr(a.one,v),X.columns),
                                          ev.serialize(getattr(b.one,v),X.columns))
        np.testing.assert_array_equal(np.sort(np.concatenate([g['ids'] for g in a.one.groups])),
                                      np.arange(len(X)))
        self.assertEqual(len(a.two.log),len(a.one.groups)*len(p.grid))
        for z in a.two.zones:
            idx=np.flatnonzero(np.max(2*abs(X.values-z['c'])/z['width'],axis=1)<=1)
            np.testing.assert_array_equal(idx,z['ids'])
            self.assertTrue(len(idx)>=p.min_points and z['D']<=p.stability_tol)
        for i,k in enumerate(a.two.labels):
            self.assertEqual(k<0,a.two.count[i]==0)
            if k>=0: self.assertTrue(a.two.M[k].iloc[i])
