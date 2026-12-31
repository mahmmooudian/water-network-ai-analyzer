"""Local monitoring API contracts and integrity tests."""
import copy
import csv
import io
import tempfile
import unittest
from pathlib import Path
try:
    from fastapi.testclient import TestClient
    from pydantic import ValidationError
    from water_network_ai.webapp.api import PACKAGE,create_app,load_store,Scenario,csv_export
    AVAILABLE=True
except ImportError:
    AVAILABLE=False

@unittest.skipUnless(AVAILABLE,"Install web extra and httpx for monitoring tests")
class WebTests(unittest.TestCase):
    def setUp(self):
        self.store=load_store();self.client=TestClient(create_app(),base_url="http://127.0.0.1")
    def test_version_consistent(self):
        from water_network_ai import __version__
        self.assertEqual(self.client.get("/api/v1/catalog").json()["version"],__version__)
        self.assertEqual(self.client.get("/openapi.json").json()["info"]["version"],__version__)
    def test_nonlocal_host_rejected(self):
        response=self.client.get("/api/v1/health",headers={"Host":"external.example"})
        self.assertEqual(response.status_code,400)
        self.assertEqual(self.client.get("/api/v1/health",headers={"Host":"localhost:8080"}).status_code,200)
    def test_catalog_complete(self):
        r=self.client.get("/api/v1/catalog");self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()["scenarios"]),3)
        for s in r.json()["scenarios"]:
            self.assertEqual(s["nodes"],22);self.assertEqual(s["links"],29);self.assertEqual(s["snapshots"],25)
    def test_scenario_shape_and_all_equipment(self):
        s=self.client.get("/api/v1/scenarios/day-profile").json()
        self.assertEqual(len(s["pressure_m"]),25);self.assertTrue(all(len(x)==22 for x in s["pressure_m"]))
        self.assertEqual({x["kind"] for x in s["nodes"]},{"junction","reservoir","tank"})
        self.assertEqual({x["kind"] for x in s["links"]},{"pipe","pump","valve"})
        self.assertEqual(s["evidence_status"],"UNVERIFIED_SIMULATION")
    def test_scenarios_matched_topology(self):
        a,b,c=self.store.scenarios.values()
        self.assertEqual(a.nodes,b.nodes);self.assertEqual(a.links,c.links)
        self.assertNotEqual(a.demand_lps,b.demand_lps)
    def test_exports_full_asset_time_grid(self):
        s=self.store.scenarios["day-profile"]
        rows=list(csv.DictReader(io.StringIO(csv_export(s))))
        self.assertEqual(len(rows),25*51);self.assertEqual(len({(x["time_h"],x["asset_id"]) for x in rows}),len(rows))
        self.assertTrue(all(x["evidence_status"]=="UNVERIFIED_SIMULATION" for x in rows))
        self.assertEqual(self.client.get("/api/v1/export/day-profile.csv").status_code,200)
    def test_export_headers(self):
        r=self.client.get("/api/v1/export/steady-profile.csv");self.assertIn("attachment",r.headers["content-disposition"]);self.assertIn("text/csv",r.headers["content-type"])
    def test_unknown_scenario_and_api(self):
        self.assertEqual(self.client.get("/api/v1/scenarios/invalid").status_code,422)
        self.assertEqual(self.client.get("/api/v1/nope").status_code,404)
    def test_no_mutating_api(self):
        for method in ("POST","PUT","DELETE","PATCH"):
            self.assertEqual(self.client.request(method,"/api/v1/scenarios/day-profile").status_code,405)
    def test_health_and_security_headers(self):
        r=self.client.get("/api/v1/health")
        self.assertTrue(r.json()["read_only"]);self.assertEqual(r.headers["x-content-type-options"],"nosniff")
        self.assertIn("frame-ancestors 'none'",r.headers["content-security-policy"])
        self.assertEqual(r.headers["cache-control"],"no-store")
    def test_static_package_and_openapi(self):
        for path in ("/","/static/app.js","/static/app.css","/openapi.json"):
            self.assertEqual(self.client.get(path).status_code,200)
        self.assertIn("Scenario",self.client.get("/openapi.json").json()["components"]["schemas"])
    def test_research_separate_evidence(self):
        v=self.client.get("/api/v1/research").json()
        self.assertEqual(v["verification"]["status"],"VERIFIED_SYNTHETIC_NUMERICAL")
        self.assertEqual(v["verification"]["remediated"]["accepted_engine_runs"],96)
        self.assertEqual(v["verification"]["fresh"]["faults_withheld"],276)
        self.assertTrue(v["graph"]);self.assertTrue(v["aggregate"]);self.assertEqual(len(v["examples"]),4)
        self.assertTrue(all(x["evidence_status"]=="ESTIMATE_UNVERIFIED" for x in v["examples"]))
        self.assertEqual(len(v["hardening"]),9)
        self.assertEqual(len(v["confirmatory"]),3)
        self.assertEqual({x["trial"] for x in v["hardening"]},{"hardening","hardening_robust","hardening_declared"})
    def test_integrity_rejects_tampering(self):
        import shutil
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);shutil.copytree(PACKAGE/"data",root,dirs_exist_ok=True)
            path=root/"day-profile.json";path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaises(ValueError):load_store(root)
    def test_schema_rejects_wrong_units_missing_times_nonfinite(self):
        base=self.store.scenarios["day-profile"].model_dump()
        for kind in ("units","time","finite","id","quality","links"):
            data=copy.deepcopy(base)
            if kind=="units":data["units"]["pressure"]="psi"
            elif kind=="time":data["times_h"][2]=1
            elif kind=="finite":data["pressure_m"][0][0]=float("nan")
            elif kind=="id":data["nodes"][1]["id"]=data["nodes"][0]["id"]
            elif kind=="quality":data["quality"]["complete"]=False
            elif kind=="links":data["links"][0]["source"]="missing"
            with self.subTest(kind=kind),self.assertRaises(ValidationError):Scenario.model_validate(data)
    def test_scenario_cannot_claim_field_verified(self):
        base=self.store.scenarios["day-profile"].model_dump();base["evidence_status"]="VERIFIED_SYNTHETIC_NUMERICAL"
        with self.assertRaises(ValidationError):Scenario.model_validate(base)
if __name__=="__main__":unittest.main()
