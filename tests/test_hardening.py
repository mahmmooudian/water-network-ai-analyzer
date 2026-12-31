"""Synthetic graph transfer, independent evidence and sparse numerical contracts."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from water_network_ai.benchmark.hardening import conditional,choose,make_graph,dataset
from water_network_ai.benchmark.hardening_robust import soft,cls,qualified_estimate
from water_network_ai.benchmark.sparse_graph import sparse_soft
from water_network_ai.benchmark.hardening_evidence import summarize,paired,TRIALS
from water_network_ai.benchmark.manifests import read_json,sha256_file
from water_network_ai.webapp.api import HardeningMetric
from pydantic import ValidationError

ROOT=Path(__file__).resolve().parents[1]
class HardeningTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((8,8));self.z=np.arange(8,dtype=float)/10
        for i,j in make_graph("banded",8,2):self.a[i,j]=self.a[j,i]=1
        self.mask=np.array([True,False,False,True,False,False,False,True]);self.obs=np.where(self.mask,np.arange(8,dtype=float),np.nan)[None,:]
    def test_observed_values_preserved(self):
        for o,t in ((1,0.),(2,.03)):
            x,sd=conditional(self.a,self.z,self.obs,self.mask,o,t)
            np.testing.assert_array_equal(x[:,self.mask],self.obs[:,self.mask]);self.assertTrue(np.isfinite(x).all());self.assertTrue((sd>0).all())
    def test_hidden_inputs_ignored(self):
        v=self.obs.copy();v[:,~self.mask]=123456.
        np.testing.assert_array_equal(conditional(self.a,self.z,v,self.mask)[0],conditional(self.a,self.z,self.obs,self.mask)[0])
        np.testing.assert_array_equal(soft(self.a,self.z,v,self.mask,2,.03,.1),soft(self.a,self.z,self.obs,self.mask,2,.03,.1))
    def test_permutation_equivariance(self):
        p=np.array([2,0,7,1,4,5,6,3]);a=self.a[np.ix_(p,p)]
        x=conditional(self.a,self.z,self.obs,self.mask)[0]
        y=conditional(a,self.z[p],self.obs[:,p],self.mask[p])[0]
        np.testing.assert_allclose(x[:,p],y,atol=1e-10)
    def test_sparse_dense_equivalence(self):
        for order in (1,2):
            expected=soft(self.a,self.z,self.obs,self.mask,order,.03,.1)
            actual=sparse_soft(self.a,self.z,self.obs,self.mask,order,.03,.1)
            np.testing.assert_allclose(expected,actual,atol=1e-10)
    def test_bad_observations_fail_closed(self):
        for method in (lambda m:conditional(self.a,self.z,self.obs,m),lambda m:soft(self.a,self.z,self.obs,m,1,.03,.1),lambda m:sparse_soft(self.a,self.z,self.obs,m,1,.03,.1)):
            with self.assertRaises(ValueError):method(np.zeros_like(self.mask))
            with self.assertRaises(ValueError):method(np.ones_like(self.mask))
    def test_asymmetric_graph_rejected(self):
        a=self.a.copy();a[0,1]=2
        for fun in (lambda:conditional(a,self.z,self.obs,self.mask),lambda:soft(a,self.z,self.obs,self.mask,1,.03,.1),lambda:sparse_soft(a,self.z,self.obs,self.mask,1,.03,.1)):
            with self.assertRaises(ValueError):fun()
    def test_minimax_baseline_fallback(self):
        rows=pd.DataFrame([{"graph":g,"family":family,"mae":value} for g,family,value in [('a','harmonic',1),('a','candidate',.5),('b','harmonic',1),('b','candidate',1.1)]])
        self.assertEqual(choose(rows)[0],"harmonic")
    def test_declared_noise_not_inferred_from_labels(self):
        self.assertEqual(cls({},0.,.25,"declared"),"sigma-0.25")
        with self.assertRaises(ValueError):cls({},0.,.1,"declared")
    def test_distinct_protocol_roles_and_frozen_hashes(self):
        seen=set()
        for trial in TRIALS:
            f=read_json(ROOT/"results"/trial/"freeze.json")
            for role in ("train","selection","calibration","blind"):
                base=ROOT/"benchmarks"/trial/role;meta=read_json(base/"manifest.json")
                for name,row in meta["files"].items():
                    self.assertNotIn(row["seed"],seen);seen.add(row["seed"]);self.assertEqual(sha256_file(base/(name+".npz")),row["sha256"])
                if role!="blind":self.assertEqual(sha256_file(base/"manifest.json"),f["data_hashes"][role])
            self.assertEqual(sha256_file(ROOT/"results"/trial/"freeze.json"),read_json(ROOT/"results"/trial/"run_manifest.json")["freeze_sha256"])
        self.assertEqual(len(seen),54)
    def test_reconciled_summary_schema(self):
        records=summarize(ROOT);self.assertEqual(len(records),9)
        self.assertTrue(all(HardeningMetric.model_validate(x) for x in records))
        with self.assertRaises(ValidationError):HardeningMetric.model_validate({**records[0],"adaptive_coverage":1.01})
    def test_explicit_research_withholding_policy(self):
        p=read_json(ROOT/"protocol/hardening_declared.json");frozen=read_json(ROOT/"results/hardening_declared/freeze.json")
        item=next(dataset(p,ROOT/"benchmarks/hardening_declared","blind",0.))
        unknown=qualified_estimate(item,p,frozen,.123)
        self.assertEqual(unknown["status"],"WITHHELD_UNKNOWN_NOISE");self.assertIsNone(unknown["estimate"])
        accepted=qualified_estimate(item,p,frozen,0.)
        self.assertEqual(accepted["status"],"ESTIMATE_UNVERIFIED")
        self.assertTrue((accepted["lower"]<=accepted["estimate"]).all())
        self.assertTrue((accepted["estimate"]<=accepted["upper"]).all())
        altered={**item,"descriptors":[len(item["mask"]),item["fraction"],0,1e6]}
        withheld=qualified_estimate(altered,p,frozen,0.)
        self.assertEqual(withheld["status"],"WITHHELD_OUT_OF_SUPPORT")
        self.assertTrue(all(withheld[k] is None for k in ("estimate","lower","upper")))
    def test_paired_statistics_no_claim_of_significance(self):
        p=paired(ROOT);self.assertEqual(len(p),3);self.assertTrue(all(x["graph_groups"]==6 for x in p))
        self.assertTrue(all(x["holm_p"]>=x["signflip_p"] for x in p))
if __name__=="__main__":unittest.main()
