"""Phase 3 invariance, group calibration and split regression tests."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from water_network_ai.benchmark.phase3 import (
    Candidate, blend_prediction, calibration_radii, candidates, conformity_q, coverage,
    disjoint, features, fit_family, keys, perturb, select_candidate, validation_parts,
    load_external, load_reserve,
)
from water_network_ai.benchmark.manifests import read_json

ROOT=Path(__file__).resolve().parents[1]
P2=read_json(ROOT/"protocol/phase2.json")
P3=read_json(ROOT/"protocol/phase3.json")
CFG=P2["tracks"]["state"]

def sample():
    return pd.DataFrame({"network":["A"]*40+["B"]*40,"scenario_id":list(range(40))*2,
        "partition":["validation"]*80,"sensor_mean":np.arange(80)*.1+30,
        "sensor_std":np.ones(80),"sensor_q10":np.arange(80)*.1+28,
        "sensor_median":np.arange(80)*.1+30.2,"sensor_q90":np.arange(80)*.1+32,
        "hidden_mean":np.arange(80)*.1+30.3})

class PhaseThreeTests(unittest.TestCase):
    def test_validation_group_disjoint_and_deterministic(self):
        f=pd.concat([sample(),sample()],ignore_index=True)
        s,c=validation_parts(f,42)
        disjoint(s,c);self.assertEqual(len(keys(s)),40);self.assertEqual(len(keys(c)),40)
        self.assertEqual(keys(s),keys(validation_parts(f.sample(frac=1,random_state=7),42)[0]))
    def test_overlap_rejected(self):
        f=sample()
        with self.assertRaises(ValueError):disjoint(f,f.iloc[:2])
        with self.assertRaises(ValueError):disjoint(f,f.iloc[:0])
    def test_centered_features_translation_invariant(self):
        f=sample()
        t=perturb(f,CFG,"offset_0.5_m",42)
        x,r=features(f,CFG,True);xx,rr=features(t,CFG,True)
        np.testing.assert_allclose(x,xx,atol=1e-13);np.testing.assert_allclose(rr-r,.5)
        np.testing.assert_array_equal(f.hidden_mean,t.hidden_mean)
    def test_forecast_centered_features_translation_invariant(self):
        cfg=P2["tracks"]["forecast"]
        f=pd.DataFrame({c:[30.,31.] for c in cfg["features"]})
        f.past_std6=[.3,.5]
        t=perturb(f,cfg,"offset_0.5_m",42)
        np.testing.assert_allclose(features(f,cfg,True)[0],features(t,cfg,True)[0])
    def test_features_fail_closed(self):
        f=sample();f.loc[0,"sensor_std"]=np.nan
        with self.assertRaises(ValueError):features(f,CFG,True)
    def test_training_only(self):
        with self.assertRaises(ValueError):fit_family(sample(),CFG,"residual_ridge",[42])
    def test_residual_prediction_translation_equivariant(self):
        f=sample().assign(partition="train")
        m=fit_family(f,CFG,"residual_ridge",[42]);p=m.predict(f)
        np.testing.assert_allclose(m.predict(perturb(f,CFG,"offset_0.5_m",42))-p,.5)
    def test_transfer_choice_minimax_not_pooled(self):
        a=Candidate("reference",0);b=Candidate("residual_ridge",1);c=Candidate("direct_ridge",1)
        d={a:[1.,1.],b:[.7,1.1],c:[.9,.95]}
        self.assertEqual(select_candidate(d,True),c)
        self.assertEqual(select_candidate(d,False),b)
        self.assertEqual(select_candidate({a:[1,1],b:[1,1]},True),a)
    def test_candidates_include_controls(self):
        cs=candidates(P3);self.assertEqual(len(cs),16);self.assertIn(Candidate("reference",0),cs)
        self.assertIn(Candidate("residual_mlp",1.),cs)
    def test_blend_endpoints(self):
        r=np.array([1.,2]);p=np.array([3.,4])
        np.testing.assert_array_equal(blend_prediction(Candidate("reference",0),p,r),r)
        np.testing.assert_array_equal(blend_prediction(Candidate("x",1),p,r),p)
        np.testing.assert_array_equal(blend_prediction(Candidate("x",.5),p,r),[2,3])
    def test_conformal_order_statistic(self):
        self.assertEqual(conformity_q(np.arange(1,21),.1),19.)
        with self.assertRaises(ValueError):conformity_q([1,2],.1)
        for bad in ([1,np.nan],[-1,1],[]):
            with self.assertRaises(ValueError):conformity_q(bad,.1)
    def test_calibration_uses_scenario_max_not_row_quantile(self):
        f=pd.DataFrame({"network":["A"]*20,"scenario_id":np.repeat(np.arange(10),2)})
        y=np.zeros(20);p=np.tile([0.,10.],10)
        self.assertEqual(calibration_radii(f,y,p,.1),{"A":10.})
    def test_coverage_scenario_all_rows(self):
        f=pd.DataFrame({"network":["A"]*4,"scenario_id":[0,0,1,1]})
        g=coverage(f,np.zeros(4),np.array([0.,2.,0.,0.]),np.ones(4),.1)
        self.assertEqual(g["row_coverage"],.75);self.assertEqual(g["scenario_coverage"],.5);self.assertEqual(g["mean_width"],2)
        self.assertAlmostEqual(g["interval_score"],7.)
    def test_perturbation_preserves_labels_and_shapes(self):
        f=sample();t=perturb(f,CFG,"feature_noise_0.15_m",42)
        pd.testing.assert_series_equal(f.hidden_mean,t.hidden_mean)
        pd.testing.assert_series_equal(f.sensor_std,t.sensor_std)
        np.testing.assert_allclose(t.sensor_q90-t.sensor_q10,f.sensor_q90-f.sensor_q10)
        pd.testing.assert_frame_equal(t,perturb(f,CFG,"feature_noise_0.15_m",42))
    def test_reserve_if_present(self):
        base=ROOT/"benchmarks/phase2"
        if not (base/"state_reserve.parquet").exists():self.skipTest("Reserve delivered separately/not public")
        a=load_reserve(base,"state",P2);b=load_reserve(base,"forecast",P2)
        self.assertEqual(len(keys(a)),300);self.assertEqual(keys(a),keys(b))
        self.assertEqual(len(a),7200);self.assertEqual(len(b),5400)
    def test_external_if_present(self):
        ext=ROOT/"benchmarks/phase3"
        if not (ext/"state_external.parquet").exists():self.skipTest("Fresh external data prepared separately")
        a=load_external(ext,"state",P2,P3);b=load_external(ext,"forecast",P2,P3)
        self.assertEqual(len(keys(a)),1000);self.assertEqual(keys(a),keys(b))
        self.assertEqual(len(a),24000);self.assertEqual(len(b),18000)

if __name__=="__main__":unittest.main()
