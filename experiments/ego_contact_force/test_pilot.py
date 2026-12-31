"""Local synthetic IO and scientific invariant checks. No real benchmark scores."""
import io
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from threadpoolctl import threadpool_limits

import pilot


def fixture(root):
    # The same schema as the documented raw shards. JPEG and force rows deliberately
    # run in opposite orders, and one label is explicitly missing.
    for subject, role, hand, level, rel in pilot.sequences('mini'):
        d = root / rel
        d.mkdir(parents=True)
        t = np.arange(36) + 1
        amplitude = {'low':2., 'high':5., 'no-contact':0.}[level]
        forces = amplitude * np.maximum(0.,1.-np.abs(t-21)/11.)
        images=[]
        for f in forces:
            buf=io.BytesIO()
            Image.new('RGB',(32,18),(int(35*f),12,16)).save(buf,format='JPEG')
            images.append(dict(bytes=buf.getvalue(),path=None))
        pix = pa.array(images, type=pa.struct([('bytes',pa.binary()),('path',pa.string())]))
        pq.write_table(pa.table({'frame':t,'image':pix}),d/pilot.FILES[0])
        grid=np.zeros((36,np.prod(pilot.SHAPE)),np.float32)
        grid[:,21]=forces*1736
        flat=pa.array([g if i!=10 else None for i,g in enumerate(grid)][::-1],
                      type=pa.list_(pa.float32()))
        pq.write_table(pa.table({'frame':t[::-1],'force':flat}),d/pilot.FILES[1])


class Checks(unittest.TestCase):
    def test_alignment_and_baselines(self):
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=2):
            root=Path(tmp)
            fixture(root)
            ids,x,force,_=pilot.read_sequence(root/next(pilot.sequences('mini'))[-1])
            self.assertEqual(ids[20],21)
            self.assertAlmostEqual(force[20],5.)
            self.assertTrue(np.isnan(force[10]))
            self.assertEqual(x.shape,(36,432))
            audit=pilot.run(root,root/'a','smoke','dev')
            self.assertEqual(audit['sequences'],6)
            res=pilot.run(root,root/'b','mini','dev')
            self.assertEqual(set(res['macro_per_subject']),{'single','median','ordered','shuffled','pooled'})
            self.assertEqual(res['subjects_with_support']['ordered']['sustained_mae_N'],1)
            self.assertLess(res['macro_per_subject']['single']['sustained_mae_N'],.25)
            self.assertEqual(res['macro_per_subject']['ordered']['rank'],1.)
            self.assertEqual(res['macro_per_subject']['median']['rank'],.5)
            self.assertEqual(audit['usable_frames'],6*(36-7-1))

    def test_splits(self):
        roles={}
        for sub,role,*_ in pilot.sequences('full'):
            roles.setdefault(role,set()).add(sub)
        self.assertEqual([len(roles[r]) for r in ('train','dev','test')],[12,3,6])
        self.assertEqual(len(set.union(*roles.values())),21)
        self.assertEqual(len(set(x[-1] for x in pilot.sequences('full'))),126)

    def test_no_future_and_no_gaps(self):
        ids=np.arange(22)
        rgb=np.arange(22,dtype=np.float32)[:,None]
        _,a=pilot.causal_features(ids,rgb,np.random.default_rng(7))
        changed=rgb.copy()
        changed[8:]=1000.
        _,b=pilot.causal_features(ids,changed,np.random.default_rng(7))
        for k in a:
            np.testing.assert_equal(a[k][0],b[k][0])
        np.testing.assert_equal(a['ordered'][0],[7,-1,-3,-7])
        np.testing.assert_equal(np.sort(a['ordered'][:,1:],axis=1),np.sort(a['shuffled'][:,1:],axis=1))
        np.testing.assert_allclose(a['pooled'][:,1:], np.tile(a['ordered'][:,1:].mean(axis=1,keepdims=True),(1,3)))
        ids[9:]+=1
        rows,_=pilot.causal_features(ids,rgb,np.random.default_rng(7))
        self.assertEqual(rows[:3].tolist(),[7,8,16])

    def test_forecast_cutoff(self):
        ids = np.arange(24)
        ids[11:] += 1
        rgb = np.arange(24, dtype=np.float32)[:, None]
        rows, features = pilot.causal_features(ids, rgb, np.random.default_rng(7), 3)
        self.assertEqual(rows.tolist(), [10, 21, 22, 23])
        np.testing.assert_equal(features['ordered'][0], [7, -1, -3, -7])
        rgb[8:] = 999
        _, changed = pilot.causal_features(ids, rgb, np.random.default_rng(7), 3)
        for mode in pilot.MODES:
            np.testing.assert_equal(features[mode][0], changed[mode][0])
        with self.assertRaises(ValueError):
            pilot.causal_features(ids, rgb, np.random.default_rng(7), -1)

    def test_metrics(self):
        y=np.r_[np.arange(1,16),np.arange(14,0,-1)].astype(float)
        frames={'id':np.arange(len(y)),'y':y}
        ideal=pilot.score(frames,y,.2,.2)
        self.assertEqual(pilot.summarize([ideal])['direction_bal_acc'],1.)
        self.assertEqual(ideal['n_interior'],len(y)-7)
        y[12]=np.nan
        s=pilot.score(frames,np.nan_to_num(y),.2,.2)
        self.assertEqual(s['n_interior'],len(y)-7-8)
        no=np.zeros(12)
        score=pilot.summarize([pilot.score({'id':np.arange(12),'y':no},no,.2,.2)])
        self.assertIsNone(score['sustained_mae_N'])
        self.assertIsNone(score['contact_f1'])

    def test_units(self):
        cell=np.zeros(np.prod(pilot.SHAPE),np.float32)
        cell[:2]=[868.,1736.]
        self.assertAlmostEqual(pilot.total_force(pa.array([cell])[0]),1.5)
        with self.assertRaises(ValueError):
            pilot.total_force(pa.array([[0.,1.]])[0])

if __name__=='__main__':
    unittest.main()
