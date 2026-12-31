"""Phase-four numerical acceptance contract and independent solver checks."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import pandas as pd
from water_network_ai.numerical import (
    Audit,Status,strict_frame,audit_series,series_arrays,display_payload,
    estimate_badge,audit_estimate,simulator_converged,
)
from water_network_ai.benchmark.manifests import read_json
from water_network_ai.benchmark.phase4 import make_case,reference,simulate,failure_variants,case_fingerprint
from water_network_ai.hydraulics import WNTRService
from water_network_ai.validation import InvalidEvidenceError
ROOT=Path(__file__).resolve().parents[1]
P=read_json(ROOT/"protocol/phase4_remediated.json")
class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.case=make_case("series",0,P);self.ref=reference(self.case)
        self.candidate=replace(self.ref,engine="epanet_2.2")
    def test_independent_analytical_balance_every_family(self):
        for f in P["case_families"]:
            c=make_case(f,0,P);a=series_arrays(reference(c),c)
            np.testing.assert_allclose(a["flow"]@c.incidence.T,a["demand"],atol=1e-12)
            np.testing.assert_allclose(a["head"]@(-c.incidence),c.signed_headloss(a["flow"]),atol=1e-10)
    def test_exact_match_qualifies_synthetic_only(self):
        a=audit_series(self.candidate,self.ref,self.case,P["tolerances"])
        self.assertTrue(a.accepted);self.assertEqual(a.status,Status.VERIFIED_SYNTHETIC);self.assertEqual(len(a.evidence_sha256),64)
        self.assertEqual(len(a.reference_sha256),64);self.assertTrue(display_payload(self.candidate,a,self.case)["data_available"])
    def test_estimate_never_verified(self):
        for v in (False,True):
            a=estimate_badge(v);self.assertFalse(a.accepted);self.assertEqual(a.status,Status.ESTIMATE)
            with self.assertRaises(InvalidEvidenceError):a.require_verified()
    def test_model_estimate_validation(self):
        good=audit_estimate([1,2],[0,1],[2,3],(2,),True)
        self.assertEqual(good.status,Status.ESTIMATE);self.assertNotIn("DOMAIN_NOT_VALIDATED",good.reasons)
        self.assertIn("DOMAIN_NOT_VALIDATED",audit_estimate([1],[0],[2],(1,),False).reasons)
        for a in (audit_estimate([1,2],[0],[3],(2,)),audit_estimate([1],[2],[3],(1,)),audit_estimate([1],[0],[np.nan],(1,)),audit_estimate(["x"],[0],[3],(1,))):
            self.assertEqual(a.status,Status.REJECTED)
    def test_non_synthetic_withheld(self):
        a=audit_series(self.candidate,self.ref,replace(self.case,synthetic_only=False),P["tolerances"])
        self.assertEqual(a.status,Status.UNVERIFIED);self.assertFalse(a.accepted)
    def test_fault_variants_rejected_and_withheld(self):
        for name,c,r in failure_variants(self.candidate,self.ref,self.case):
            with self.subTest(name=name):
                a=audit_series(c,r,self.case,P["tolerances"])
                self.assertFalse(a.accepted);self.assertFalse(display_payload(c,a,self.case)["data_available"])
    def test_mutated_values_cannot_reuse_audit(self):
        a=audit_series(self.candidate,self.ref,self.case,P["tolerances"])
        changed=replace(self.candidate,pressure=self.candidate.pressure+0.001)
        with self.assertRaises(InvalidEvidenceError):display_payload(changed,a,self.case)
    def test_case_fingerprint_binds_parameters(self):
        a=audit_series(self.candidate,self.ref,self.case,P["tolerances"])
        with self.assertRaises(InvalidEvidenceError):display_payload(self.candidate,a,replace(self.case,source_head=self.case.source_head+1))
    def test_wrong_audit_source(self):
        a=audit_series(self.candidate,self.ref,self.case,P["tolerances"])
        with self.assertRaises(InvalidEvidenceError):display_payload(replace(self.candidate,engine="wntr_newton"),a,self.case)
    def test_finite_reference_corruption(self):
        a=audit_series(self.candidate,replace(self.ref,head=self.ref.head+1),self.case,P["tolerances"])
        self.assertEqual(a.reasons,("INCONSISTENT_ANALYTICAL_REFERENCE",))
    def test_tolerance_contract(self):
        for v in ({},dict(P["tolerances"],head_m=-1),dict(P["tolerances"],head_m="bad")):
            self.assertEqual(audit_series(self.candidate,self.ref,self.case,v).status,Status.REJECTED)
    def test_convergence_code(self):
        self.assertTrue(simulator_converged(SimpleNamespace(error_code=None)))
        self.assertTrue(simulator_converged(SimpleNamespace(error_code=1)))
        for v in (SimpleNamespace(),SimpleNamespace(error_code=0),SimpleNamespace(error_code="unknown")):self.assertFalse(simulator_converged(v))
    def test_frame_accepts_column_reorder_but_not_row_reorder(self):
        f=pd.DataFrame({"x":[1,2],"y":[3,4]},index=[0,1]);np.testing.assert_array_equal(strict_frame(f,[0,1],["y","x"],"TEST"),[[3,1],[4,2]])
        with self.assertRaises(InvalidEvidenceError):strict_frame(f.iloc[::-1],[0,1],["x","y"],"TEST")
    def test_report_audit_payload_json(self):
        import json
        a=audit_series(self.candidate,self.ref,self.case,P["tolerances"])
        text=json.dumps(display_payload(self.candidate,a,self.case),allow_nan=False)
        self.assertIn("VERIFIED_SYNTHETIC_NUMERICAL",text)
    def test_both_solvers_actual_toy_case(self):
        if not WNTRService.available():self.skipTest("Optional WNTR not installed")
        c=make_case("parallel",1,P);r=reference(c)
        for engine in ("epanet_2.2","wntr_newton"):
            candidate,_,_=simulate(c,engine,P["newton_tol"])
            self.assertTrue(audit_series(candidate,r,c,P["tolerances"]).accepted)
    def test_legacy_adapter_provenance(self):
        if not WNTRService.available():self.skipTest("Optional WNTR not installed")
        import wntr
        from water_network_ai.benchmark.phase4 import build_wn
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"toy.inp";wntr.network.write_inpfile(build_wn(self.case),str(path))
            x=WNTRService.simulate_pressures(path,["a"])
            self.assertEqual(x.attrs["evidence_status"],"UNVERIFIED_SIMULATION");self.assertEqual(len(x),len(self.case.times))
            with self.assertRaises(InvalidEvidenceError):WNTRService.simulate_pressures(path,[])
    def test_corrected_fresh_case_fingerprint_disjoint(self):
        fresh=read_json(ROOT/"protocol/phase4_fresh.json")
        a={case_fingerprint(make_case(f,i,P)) for f in P["case_families"] for i in range(P["cases_per_family"])}
        b={case_fingerprint(make_case(f,i,fresh)) for f in fresh["case_families"] for i in range(fresh["cases_per_family"])}
        self.assertEqual(len(a),48);self.assertEqual(len(b),48);self.assertFalse(a&b)
    def test_fake_accepted_audit_without_binding(self):
        with self.assertRaises(InvalidEvidenceError):
            display_payload(self.candidate,Audit(Status.VERIFIED_SYNTHETIC,source=self.candidate.engine),self.case)
if __name__=="__main__":unittest.main()
