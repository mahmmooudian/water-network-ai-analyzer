"""Automated unit tests for Water Network AI Analyzer."""

import unittest

import numpy as np
import pandas as pd

from main import (
    AppConfig,
    SchemaDetector,
    IQRClipper,
    SurrogatePSOOptimizer,
)


class TestSchemaDetection(unittest.TestCase):

    def test_detect_network_columns(self):
        df = pd.DataFrame(columns=[
            "PRV-1",
            "PRV-2",
            "J-101-B",
            "J-201",
            "Demand",
            "PRV_Status",
        ])

        schema = SchemaDetector.detect(df)

        self.assertEqual(schema.prv_columns, [
            "PRV-1", "PRV-2"
        ])
        self.assertEqual(
            schema.point_after_valve_columns,
            ["J-101-B"]
        )
        self.assertEqual(
            schema.critical_point_columns,
            ["J-201"]
        )
        self.assertEqual(schema.demand_column, "Demand")
        self.assertIn("PRV_Status", schema.ignored_columns)

    def test_legacy_demand_priority(self):
        df = pd.DataFrame(columns=[
            "Demand", "P-676"
        ])

        schema = SchemaDetector.detect(df)

        self.assertEqual(schema.demand_column, "P-676")

    def test_missing_required_columns(self):
        schema = SchemaDetector.detect(
            pd.DataFrame(columns=["PRV-1"])
        )

        with self.assertRaises(ValueError):
            SchemaDetector.validate_for_critical_model(
                schema
            )

    def test_pso_requires_prv_columns(self):
        schema = SchemaDetector.detect(
            pd.DataFrame(columns=[
                "J-101-B",
                "J-201",
                "Demand",
            ])
        )

        with self.assertRaises(ValueError):
            SchemaDetector.validate_for_pso(schema)


class TestPreprocessing(unittest.TestCase):

    def test_transform_requires_fit(self):
        clipper = IQRClipper()

        with self.assertRaises(RuntimeError):
            clipper.transform([[100.0]])

    def test_iqr_clips_outliers(self):
        clipper = IQRClipper()

        clipper.fit([[0.0], [1.0], [2.0], [3.0]])

        result = clipper.transform([
            [-100.0],
            [100.0],
        ])

        np.testing.assert_allclose(
            result,
            [[-1.5], [4.5]]
        )

    def test_constant_feature(self):
        clipper = IQRClipper()

        clipper.fit([[5.0], [5.0], [5.0]])

        result = clipper.transform([
            [10.0], [-10.0]
        ])

        np.testing.assert_allclose(
            result,
            [[5.0], [5.0]]
        )

    def test_transform_does_not_change_fitted_bounds(self):
        clipper = IQRClipper()

        clipper.fit([[0.0], [1.0], [2.0], [3.0]])

        lower = clipper.lower_.copy()
        upper = clipper.upper_.copy()

        clipper.transform([[10000.0]])

        np.testing.assert_array_equal(
            clipper.lower_, lower
        )

        np.testing.assert_array_equal(
            clipper.upper_, upper
        )


class TestPSO(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig(
            random_state=42,
            pso_particles=8,
            pso_iterations=8,
        )

    @staticmethod
    def predictor(settings, demand):
        return np.asarray(settings) - demand

    def test_requires_prv_variables(self):
        optimizer = SurrogatePSOOptimizer(
            self.config
        )

        with self.assertRaises(ValueError):
            optimizer.optimize_hour(
                demand=5.0,
                prv_bounds=[],
                downstream_predictor=self.predictor,
            )

    def test_invalid_bounds(self):
        optimizer = SurrogatePSOOptimizer(
            self.config
        )

        for bounds in [
            [(40.0, 20.0)],
            [(20.0, 20.0)],
            [(20.0, np.inf)],
        ]:
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    optimizer.optimize_hour(
                        demand=5.0,
                        prv_bounds=bounds,
                        downstream_predictor=self.predictor,
                    )

    def test_convergence_and_operating_bounds(self):
        optimizer = SurrogatePSOOptimizer(
            self.config
        )

        settings, pressures, score, history = (
            optimizer.optimize_hour(
                demand=5.0,
                prv_bounds=[
                    (20.0, 50.0),
                    (18.0, 48.0),
                ],
                downstream_predictor=self.predictor,
            )
        )

        self.assertEqual(settings.shape, (2,))
        self.assertEqual(pressures.shape, (2,))
        self.assertTrue(np.isfinite(score))

        self.assertTrue(
            np.all(settings >= [20.0, 18.0])
        )

        self.assertTrue(
            np.all(settings <= [50.0, 48.0])
        )

        self.assertEqual(
            len(history),
            self.config.pso_iterations + 1
        )

        self.assertTrue(
            np.all(np.diff(history) <= 1e-10)
        )

    def test_deterministic_optimization(self):
        first = SurrogatePSOOptimizer(self.config)
        second = SurrogatePSOOptimizer(self.config)

        kwargs = dict(
            demand=5.0,
            prv_bounds=[(20.0, 50.0)],
            downstream_predictor=self.predictor,
        )

        result_a = first.optimize_hour(**kwargs)
        result_b = second.optimize_hour(**kwargs)

        np.testing.assert_allclose(
            result_a[0], result_b[0]
        )

        np.testing.assert_allclose(
            result_a[3], result_b[3]
        )

        self.assertAlmostEqual(
            result_a[2], result_b[2]
        )


if __name__ == "__main__":
    unittest.main()
