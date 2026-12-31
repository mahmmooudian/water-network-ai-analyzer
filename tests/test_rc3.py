"""Fixed-policy confirmation, grouping, and private aggregate schema tests."""
import csv,tempfile,unittest
from pathlib import Path
import pandas as pd
from water_network_ai.benchmark.rc3_confirmatory import paired_stats,interval_stats,family
from water_network_ai.benchmark.rc3_evidence import summarize
from water_network_ai.benchmark.field_evidence import evaluate_aggregate_records,COLUMNS
from water_network_ai.benchmark.manifests import read_json,sha256_file
from water_network_ai.webapp.api import ConfirmatoryMetric
from pydantic import ValidationError
ROOT=Path(__file__).resolve().parents[1]
class RC3Tests(unittest.TestCase):
    def test_fixed_family_and_unknown_noise(self):
        p=read_json(ROOT/"protocol/rc3_confirmatory.json")
        self.assertEqual(family(p,0.),"harmonic");self.assertEqual(family(p,.25),"head-mean")
        with self.assertRaises(ValueError):family(p,.123)
    def test_graph_level_signs_not_rows(self):
        # Multiple observations from each graph are not independent graph wins.
        rows=[dict(noise=.25,graph=g,harmonic_mae=1.,selected_mae=v) for g,v in [("a",.5),("b",1.5)] for _ in range(50 if g=="a" else 1)]
        result=paired_stats(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(result.graphs,2);self.assertEqual(result.wins,1);self.assertEqual(result.losses,1);self.assertEqual(result.sign_p,1.)
    def test_simultaneous_coverage_grouping(self):
        rows=[dict(noise=0.,graph=g,fixed_covered=True,adaptive_covered=c,fixed_width=1.,adaptive_width=1.) for g,c in [("a",True),("a",False),("b",True),("b",True)]]
        x=interval_stats(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(x.adaptive_graph_success,1);self.assertAlmostEqual(x.adaptive_graph_coverage,.5)
        self.assertAlmostEqual(x.adaptive_scenario_coverage,.75)
    def test_frozen_data_distinct_and_hashes(self):
        b=ROOT/"benchmarks/rc3_confirmatory";o=ROOT/"results/rc3_confirmatory"
        f=read_json(o/"freeze.json");run=read_json(o/"run_manifest.json");seen=set()
        for role in ("calibration","blind"):
            m=read_json(b/role/"manifest.json")
            self.assertEqual(len(m["files"]),24 if role=="calibration" else 36)
            for name,v in m["files"].items():
                self.assertNotIn(v["seed"],seen);seen.add(v["seed"]);self.assertEqual(sha256_file(b/role/(name+".npz")),v["sha256"])
        self.assertEqual(sha256_file(b/"calibration/manifest.json"),f["calibration_manifest_hash"])
        self.assertEqual(sha256_file(b/"blind/manifest.json"),run["blind_manifest_sha256"])
        self.assertEqual(sha256_file(o/"freeze.json"),run["freeze_sha256"])
        self.assertEqual(len(seen),60)
    def test_confirmatory_schema_counts(self):
        x=summarize(ROOT);self.assertEqual(len(x),3)
        for row in x:ConfirmatoryMetric.model_validate(row)
        with self.assertRaises(ValidationError):ConfirmatoryMetric.model_validate({**x[0],"wins":99})
    def test_field_aggregate_fixture_and_checks(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"invented.csv";rows=[["G-0001",0,40,41,40.5,39,42],["G-0002",0,30,29,29.5,29,31]]
            def write(header,records):
                with path.open("w",newline="") as f:
                    writer=csv.writer(f);writer.writerow(header);writer.writerows(records)
            write(COLUMNS,rows);r=evaluate_aggregate_records(path)
            self.assertEqual(r["groups"],2);self.assertEqual(r["estimate_macro_mae_m"],.5);self.assertEqual(r["reference_macro_mae_m"],1.)
            self.assertNotIn("G-0001",str(r))
            write((*COLUMNS,"location"),[r+["unapproved"] for r in rows])
            with self.assertRaises(ValueError):evaluate_aggregate_records(path)
            write(COLUMNS,[rows[0],rows[0]])
            with self.assertRaises(ValueError):evaluate_aggregate_records(path)
            write(COLUMNS,[["G-0001",0,40,41,42,43,44]])
            with self.assertRaises(ValueError):evaluate_aggregate_records(path)
if __name__=="__main__":unittest.main()
