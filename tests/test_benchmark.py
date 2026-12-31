"""Phase-two scientific protocol regressions; no private network data needed."""
from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from water_network_ai.benchmark.manifests import canonical_hash,check_source,sha256_file,write_json
from water_network_ai.benchmark.prepare import read_keys,sensor_mask,duplicate_audit,forecast_features
from water_network_ai.benchmark.splits import build_split,audit_split,partition_rows,fold_rows
from water_network_ai.benchmark.evaluate import load_benchmark,metrics,scenario_summary,bootstrap_mae

FRACTIONS={"train":.6,"validation":.15,"test":.15,"reserve":.1}
ROOT=Path(__file__).resolve().parents[1]
class SourceAuditTests(unittest.TestCase):
    def test_complete_keys(self):
        keys=pd.DataFrame([(s,t) for s in range(3) for t in range(4)],columns=["scenario_id","time_id"])
        self.assertEqual(len(read_keys(keys,3,4)),12)
        for bad in (pd.concat([keys.iloc[:-1],keys.iloc[:1]]),keys.iloc[:-1],keys.assign(time_id=keys.time_id+.1)):
            with self.subTest(bad=len(bad)),self.assertRaises(ValueError):
                read_keys(bad,3,4)

    def test_sensor_disjoint_reproducible_order_independent(self):
        names=[str(i) for i in range(21)]
        a,b=sensor_mask(names,"synthetic",.2,42)
        self.assertEqual(len(a),5)
        self.assertEqual((a,b),sensor_mask(names[::-1],"synthetic",.2,42))
        self.assertFalse(set(a)&set(b));self.assertEqual(set(a+b),set(names))

    def test_cross_group_duplicate_detection(self):
        arr=np.array([[1,2],[1,2],[2,3],[1,2]],dtype=float)
        a=duplicate_audit(arr,np.array([0,0,1,2]))
        self.assertEqual(a["within_scenario_exact_repeat_rows"],1)
        self.assertEqual(a["cross_scenario_exact_repeat_rows"],1)
        self.assertEqual(a["affected_groups"],2)

    def test_checksum_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a";p.write_bytes(b"abc")
            e={"network":"toy","size_bytes":3,"sha256":sha256_file(p)}
            check_source(p,e)
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):check_source(p,e)

class SplitTests(unittest.TestCase):
    def setUp(self):
        self.groups=pd.DataFrame([(n,i) for n in ("a","b","c") for i in range(100)],columns=["network","scenario_id"])
        self.split=build_split(self.groups,FRACTIONS,42)
    def test_exact_group_counts_and_determinism(self):
        for parts in self.split["groups"].values():
            self.assertEqual({k:len(v) for k,v in parts.items()},{"train":60,"validation":15,"test":15,"reserve":10})
        self.assertEqual(self.split,build_split(self.groups.sample(frac=1,random_state=13),FRACTIONS,42))
    def test_tampered_split_fails(self):
        bad=copy.deepcopy(self.split);bad["groups"]["a"]["test"].append(bad["groups"]["a"]["train"][0])
        with self.assertRaises(ValueError):audit_split(self.groups,bad)
    def test_hash_tamper_fails(self):
        bad=copy.deepcopy(self.split);bad["seed"]=123
        with self.assertRaises(ValueError):audit_split(self.groups,bad)
    def test_unknown_scenario_fails(self):
        bad=pd.DataFrame({"network":["d"],"scenario_id":[0]})
        with self.assertRaises(ValueError):partition_rows(bad,self.split)
    def test_network_scope_and_blind_groups(self):
        frame=partition_rows(self.groups,self.split)
        a,b,c=fold_rows(frame,"b")
        self.assertEqual(set(a.network),{"a","c"})
        self.assertEqual(set(b.network),{"a","c"})
        self.assertEqual(set(c.network),{"b"})
        self.assertNotIn("reserve",set(pd.concat([a,b,c]).partition))
        self.assertEqual((len(a),len(b),len(c)),(120,30,15))

class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.a=pd.DataFrame([(n,s,t,float(100*s+10*t)) for n in ("a",) for s in (0,1) for t in range(10)],columns=["network","scenario_id","time_id","all_mean"])
    def test_no_future_or_cross_scenario(self):
        f=forecast_features(self.a)
        self.assertEqual(len(f),8)
        self.assertTrue((f.max_feature_time<f.target_time).all())
        row=f[(f.scenario_id==1)&(f.target_time==6)].iloc[0]
        self.assertEqual(row.lag_1,150);self.assertEqual(row.lag_6,100)
        self.assertEqual(row.next_mean,160)
    def test_future_target_cannot_change_prior_features(self):
        x=forecast_features(self.a)
        a=self.a.copy();a.loc[(a.scenario_id==0)&(a.time_id>=6),"all_mean"]+=1000
        y=forecast_features(a)
        cols=["lag_1","lag_2","lag_4","lag_6","past_mean6","past_std6"]
        np.testing.assert_array_equal(x[(x.scenario_id==0)&(x.target_time==6)][cols],y[(y.scenario_id==0)&(y.target_time==6)][cols])
    def test_gap_rejected(self):
        with self.assertRaises(ValueError):forecast_features(self.a.drop(index=2))

class MetricTests(unittest.TestCase):
    def test_metrics(self):
        m=metrics([1,2],[2,1])
        self.assertEqual(m["mae"],1);self.assertEqual(m["rmse"],1)
        self.assertEqual(m["bias"],0)
    def test_cluster_bootstrap_reproducible(self):
        df=pd.DataFrame({"network":["a","a","a","b"],"scenario_id":[1,1,2,1]})
        s=scenario_summary(df,[0,0,0,0],[1,1,2,3])
        self.assertEqual(s.rows.sum(),4)
        self.assertEqual(bootstrap_mae(s,42,30),bootstrap_mae(s,42,30))

class DeliveredBenchmarkTests(unittest.TestCase):
    def test_actual_prepared_data_reserve_separation(self):
        import json
        p=ROOT/"benchmarks"/"phase2"
        if not (p/"state_benchmark.parquet").exists():self.skipTest("Optional aggregate benchmark files not installed.")
        protocol=json.loads((ROOT/"protocol/phase2.json").read_text())
        for track,rows in (("state",64800),("forecast",48600)):
            df=load_benchmark(p,track,protocol)
            self.assertEqual(len(df),rows)
            self.assertNotIn("reserve",set(df.partition))
    def test_loader_rejects_reserve_row(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);f=d/"state_benchmark.parquet"
            pd.DataFrame({"partition":["reserve"]}).to_parquet(f,index=False)
            protocol={"protocol_id":"toy","tracks":{"state":{}}}
            write_json(d/"data_manifest.json",{"protocol_id":"toy","protocol_hash":canonical_hash(protocol),"files":{f.name:{"sha256":sha256_file(f),"rows":1}}})
            with self.assertRaisesRegex(ValueError,"Reserved"):
                load_benchmark(d,"state",protocol)

if __name__=="__main__":unittest.main()
