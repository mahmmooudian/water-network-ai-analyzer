"""Phase-one acceptance tests: explicit evidence, canonical import path, trusted artifacts."""
from __future__ import annotations
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from water_network_ai.contracts import AppConfig, OptimizationResult, PSOHourResult
from water_network_ai.data import CSVService, SchemaDetector
from water_network_ai.models import XGBoostRegressionService
from water_network_ai.optimization import SurrogatePSOOptimizer
from water_network_ai.preprocessing import IQRClipper
from water_network_ai.validation import InvalidEvidenceError, finite_scalar, finite_vector, prediction_matrix

class ContractTests(unittest.TestCase):
    def test_configuration_rejects_invalid_numeric_values(self):
        for args in ({"pso_particles":0},{"pso_iterations":0},{"test_size":1},{"cv_folds":1},
                     {"pressure_target_weight":float("nan")},{"min_pressure":70},{"pso_w_max":0.1},
                     {"min_prv":80},{"min_training_rows":20,"max_training_rows":10}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                AppConfig(**args)

    def test_prediction_shapes(self):
        np.testing.assert_array_equal(prediction_matrix([1,2],2,"scalar"),[[1],[2]])
        np.testing.assert_array_equal(prediction_matrix([1,2],1,"single-row"),[[1,2]])

    def test_prediction_rejects_nonfinite_empty_wrong_shape(self):
        cases=[np.empty((2,0)),np.ones((3,1)),np.ones((2,1,1)),[[1],[np.inf]],[[1],[np.nan]],["x","y"]]
        for value in cases:
            with self.subTest(value=repr(value)), self.assertRaises(InvalidEvidenceError):
                prediction_matrix(value,2,"evidence")
        with self.assertRaises(InvalidEvidenceError):
            prediction_matrix([[1,2],[3,4]],2,"target",1)

    def test_finite_inputs(self):
        for value in (float("nan"),float("inf"),"wrong",None):
            with self.subTest(value=value),self.assertRaises(InvalidEvidenceError):
                finite_scalar(value,"demand")
        with self.assertRaises(InvalidEvidenceError):
            finite_vector([1,2],1,"reference")

    def test_export_explicitly_unverified(self):
        row=PSOHourResult(1,1.0,np.array([1.]),np.array([2.]),np.array([3.]),0.1,[0.1])
        result=OptimizationResult([row],["v"],["d"],["c"],0.5).to_dataframe()
        self.assertEqual(result.loc[0,"Evidence_Status"],"SURROGATE_ONLY_UNVERIFIED")

    def test_export_rejects_missing_and_misaligned_results(self):
        for critical in (None,np.array([np.inf]),np.array([1.,2.])):
            item=PSOHourResult(1,1.0,np.array([1.]),np.array([2.]),critical,0.1,[0.1])
            with self.subTest(critical=critical),self.assertRaises(InvalidEvidenceError):
                OptimizationResult([item],["v"],["d"],["c"],1.0).to_dataframe()

class DataTests(unittest.TestCase):
    def test_csv_rejects_duplicate_headers(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"sample.csv"
            path.write_text("Demand, demand\n1,2\n")
            with self.assertRaisesRegex(ValueError,"unique"):
                CSVService.load(path)

    def test_csv_roundtrip(self):
        frame=pd.DataFrame({"PRV-1":[1,2],"Demand":[3,4]})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"sample.csv"; CSVService.save(frame,path)
            pd.testing.assert_frame_equal(CSVService.load(path),frame)

    def test_schema_rejects_ambiguous_columns(self):
        for names in (["demand","Demand"],["","PRV-1"],["J-101"," J-101 "]):
            with self.subTest(names=names),self.assertRaises(ValueError):
                SchemaDetector.detect(pd.DataFrame(columns=names))

    def test_iqr_invalid_fit_and_transform(self):
        for value in ([[1,np.nan]],[[1,np.inf]],[],[1,2,3]):
            with self.subTest(value=value),self.assertRaises(ValueError):
                IQRClipper().fit(value)
        f=IQRClipper().fit([[1,2],[3,4]])
        for value in ([[1]],[[1,np.inf]]):
            with self.subTest(value=value),self.assertRaises(ValueError):
                f.transform(value)

class OptimizerEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.config=AppConfig(pso_particles=4,pso_iterations=2)
    @staticmethod
    def toy(settings,demand):
        return np.asarray(settings)
    def call(self,**kwargs):
        opts=dict(demand=1.0,prv_bounds=[(1.0,2.0)],downstream_predictor=self.toy)
        opts.update(kwargs)
        return SurrogatePSOOptimizer(self.config).optimize_hour(**opts)

    def test_invalid_critical_callback_fails_closed(self):
        for kind in ("nan","inf","empty","wrong","3d"):
            def bad(values,demand):
                n=len(np.atleast_2d(values))
                return {"nan":np.full((n,1),np.nan),"inf":np.full((n,1),np.inf),
                        "empty":np.empty((n,0)),"wrong":np.ones((n+1,1)),"3d":np.ones((n,1,1))}[kind]
            with self.subTest(kind=kind),self.assertRaises(InvalidEvidenceError):
                self.call(critical_predictor=bad)

    def test_invalid_downstream_does_not_return_candidate(self):
        with self.assertRaises(InvalidEvidenceError):
            self.call(downstream_predictor=lambda x,d:np.full((len(x),1),np.nan))

    def test_invalid_demand_and_reference_inputs(self):
        for kwargs in ({"demand":np.nan},{"reference_settings":np.array([1.,2.])},
                       {"previous_settings":np.array([np.inf])}):
            with self.subTest(kwargs=kwargs),self.assertRaises(InvalidEvidenceError):
                self.call(**kwargs)

    def test_valid_toy_result_remains_finite(self):
        _,pred,score,history=self.call(critical_predictor=lambda x,d:np.asarray(x))
        self.assertTrue(np.isfinite(pred).all() and np.isfinite(score))
        self.assertTrue(np.isfinite(history).all())

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        x=np.linspace(0,1,50)
        cls.frame=pd.DataFrame({"input":x,"other":rng.normal(size=50),"target":2*x+0.05*rng.normal(size=50)})
        cls.config=AppConfig(search_iterations=1,cv_folds=2)

    def test_label_leakage_and_duplicate_names(self):
        s=XGBoostRegressionService(self.config)
        for f,t in ((["target"],["target"]),(["input","input"],["target"]),(["input"],["target","target"])):
            with self.subTest(f=f,t=t),self.assertRaises(ValueError):
                s.train(self.frame,f,t,tune=False)

    def test_trusted_model_gate(self):
        s=XGBoostRegressionService(self.config)
        with patch("water_network_ai.models.joblib.load") as load:
            with self.assertRaisesRegex(ValueError,"trusted"):
                s.load("untrusted.joblib")
            load.assert_not_called()

    def test_train_predict_persist_roundtrip(self):
        s=XGBoostRegressionService(self.config)
        r=s.train(self.frame,["input","other"],["target"],tune=False)
        self.assertEqual(r.y_pred.ndim,2)
        self.assertTrue(np.isfinite(r.y_pred).all())
        values=self.frame.iloc[:4][["input","other"]]
        expected=s.predict_frame(values)
        with self.assertRaises(ValueError):
            s.predict_frame(pd.DataFrame({"input":[np.nan],"other":[np.nan]}))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"test.joblib"
            s.save(path)
            other=XGBoostRegressionService(self.config); other.load(path,trusted=True)
            pd.testing.assert_frame_equal(expected,other.predict_frame(values))

    def test_feature_count_preserved_when_column_missing_in_fold(self):
        pipeline=XGBoostRegressionService(self.config)._build_pipeline(False)
        X=np.column_stack([np.arange(20,dtype=float),np.full(20,np.nan)])
        pipeline.fit(X,np.arange(20,dtype=float))
        self.assertEqual(pipeline.named_steps["iqr"].lower_.shape,(2,))
        self.assertTrue(np.isfinite(pipeline.predict([[3.,np.nan]])).all())

class IntegrationTests(unittest.TestCase):
    def test_canonical_core_imports(self):
        for module in ("contracts","data","preprocessing","models","optimization","validation","cli"):
            with self.subTest(module=module):
                self.assertIsNotNone(importlib.import_module("water_network_ai."+module))
        from main import XGBoostRegressionService as compat
        self.assertIs(compat,XGBoostRegressionService)

    def test_core_does_not_import_gui(self):
        cmd=[sys.executable,"-c","import water_network_ai.models,sys; assert 'tkinter' not in sys.modules"]
        subprocess.run(cmd,check=True,capture_output=True)

    def test_plot_factory_smoke(self):
        import matplotlib
        matplotlib.use("Agg",force=True)
        from water_network_ai.plots import PlotFactory
        import matplotlib.pyplot as plt
        f=PlotFactory.descriptive_boxplot(pd.DataFrame({"a":[1,2,3]}),"Toy data")
        self.assertGreater(len(f.axes),0);plt.close(f)
        data=pd.DataFrame({"x":np.linspace(0,1,40),"y":np.linspace(0,2,40)})
        r=XGBoostRegressionService(AppConfig()).train(data,["x"],["y"],tune=False)
        for fig in (PlotFactory.actual_vs_predicted(r),PlotFactory.feature_importance(r)):
            self.assertGreater(len(fig.axes),0);plt.close(fig)

    def test_desktop_module_import_without_creating_window(self):
        mod=importlib.import_module("water_network_ai.desktop")
        self.assertTrue(callable(mod.WaterNetworkApp))

    def test_reference_adapter_on_small_synthetic_network(self):
        from water_network_ai.hydraulics import WNTRService
        if not WNTRService.available():
            self.skipTest("optional WNTR dependency unavailable")
        import wntr
        # Isolated illustrative model only, no data from any operating network.
        with tempfile.TemporaryDirectory() as d:
            net=wntr.network.WaterNetworkModel()
            net.add_reservoir("source",base_head=40)
            net.add_junction("sample",base_demand=0.0001,elevation=0)
            net.add_pipe("demo_pipe","source","sample",length=100,diameter=0.2,roughness=100)
            inp=Path(d)/"toy.inp";wntr.network.write_inpfile(net,str(inp))
            result=WNTRService.simulate_pressures(inp,["sample"])
            self.assertEqual(list(result.columns),["sample"])
            self.assertTrue(np.isfinite(result.to_numpy()).all())
            self.assertEqual(result.index.name,"Hour")
            with self.assertRaises(InvalidEvidenceError):
                WNTRService.simulate_pressures(inp,["sample","missing"])
            self.assertEqual(sorted(x.name for x in Path(d).iterdir()),["toy.inp"])

if __name__=="__main__": unittest.main()
