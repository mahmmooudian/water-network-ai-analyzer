"""Legacy surrogate research evaluation isolated from application and simulator."""
from __future__ import annotations
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np
from .contracts import AppConfig
from .validation import finite_scalar, finite_vector, prediction_matrix, InvalidEvidenceError

class SurrogatePSOOptimizer:
    """
    Optimize PRV settings against learned pressure surrogate models.

    The downstream predictor is vectorized: it receives an ``(n, n_prv)``
    matrix and returns an ``(n, n_downstream)`` matrix. An optional critical
    predictor can extend the objective so pressure constraints are enforced at
    critical points as well as downstream valve points.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.rng = np.random.default_rng(config.random_state)

    def optimize_hour(
        self,
        *,
        demand: float,
        prv_bounds: Sequence[Tuple[float, float]],
        downstream_predictor: Callable[[np.ndarray, float], np.ndarray],
        critical_predictor: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        previous_settings: Optional[np.ndarray] = None,
        reference_settings: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, List[float]]:
        demand = finite_scalar(demand, "Demand")
        n_prv = len(prv_bounds)
        if n_prv < 1:
            raise ValueError("PSO requires at least one PRV variable.")

        lower = np.array([b[0] for b in prv_bounds], dtype=float)
        upper = np.array([b[1] for b in prv_bounds], dtype=float)
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("PRV bounds must be finite.")
        if np.any(upper <= lower):
            raise ValueError("Every PRV upper bound must be greater than lower bound.")

        if previous_settings is not None:
            previous_settings = finite_vector(previous_settings, n_prv, "Previous settings")
        if reference_settings is not None:
            reference_settings = finite_vector(reference_settings, n_prv, "Reference settings")
        particles = self.rng.uniform(lower, upper, size=(self.config.pso_particles, n_prv))
        if reference_settings is not None and len(reference_settings) == n_prv:
            particles[0] = np.clip(reference_settings, lower, upper)
        if previous_settings is not None and len(previous_settings) == n_prv and self.config.pso_particles > 1:
            particles[1] = np.clip(previous_settings, lower, upper)

        span = upper - lower
        vmax = span * self.config.pso_velocity_fraction
        velocities = self.rng.uniform(-vmax, vmax, size=particles.shape)

        def evaluate(settings_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            settings_matrix = np.atleast_2d(np.asarray(settings_matrix, dtype=float))
            downstream = prediction_matrix(
                downstream_predictor(settings_matrix, demand), len(settings_matrix), "Downstream surrogate"
            )
            constrained = downstream
            if critical_predictor is not None:
                critical = prediction_matrix(
                    critical_predictor(downstream, demand), len(settings_matrix), "Critical surrogate"
                )
                constrained = np.concatenate([downstream, critical], axis=1)

            low_violation = np.maximum(self.config.min_pressure - constrained, 0.0)
            high_violation = np.maximum(constrained - self.config.max_pressure, 0.0)
            violation_penalty = self.config.pressure_violation_weight * np.mean(
                low_violation ** 2 + high_violation ** 2, axis=1
            )
            target_penalty = self.config.pressure_target_weight * np.mean(
                (constrained - self.config.target_pressure) ** 2, axis=1
            )

            stability_penalty = np.zeros(settings_matrix.shape[0], dtype=float)
            if previous_settings is not None:
                stability_penalty = self.config.stability_weight * np.mean(
                    (settings_matrix - previous_settings) ** 2, axis=1
                )

            reference_penalty = np.zeros(settings_matrix.shape[0], dtype=float)
            if reference_settings is not None:
                reference_penalty = self.config.reference_weight * np.mean(
                    (settings_matrix - reference_settings) ** 2, axis=1
                )

            scores = violation_penalty + target_penalty + stability_penalty + reference_penalty
            if not np.isfinite(scores).all():
                raise InvalidEvidenceError("Objective evaluation returned non-finite evidence.")
            return scores.astype(float), downstream

        pbest = particles.copy()
        pbest_scores, _ = evaluate(particles)
        g_idx = int(np.argmin(pbest_scores))
        gbest = pbest[g_idx].copy()
        gbest_score = float(pbest_scores[g_idx])
        history = [gbest_score]

        for iteration in range(self.config.pso_iterations):
            progress = iteration / max(1, self.config.pso_iterations - 1)
            inertia = self.config.pso_w_max - (
                self.config.pso_w_max - self.config.pso_w_min
            ) * progress

            r1 = self.rng.random(size=particles.shape)
            r2 = self.rng.random(size=particles.shape)
            velocities = (
                inertia * velocities
                + self.config.pso_c1 * r1 * (pbest - particles)
                + self.config.pso_c2 * r2 * (gbest - particles)
            )
            velocities = np.clip(velocities, -vmax, vmax)
            particles = np.clip(particles + velocities, lower, upper)

            scores, _ = evaluate(particles)
            improved = scores < pbest_scores
            if np.any(improved):
                pbest[improved] = particles[improved]
                pbest_scores[improved] = scores[improved]
                candidate_idx = int(np.argmin(pbest_scores))
                candidate_score = float(pbest_scores[candidate_idx])
                if candidate_score < gbest_score:
                    gbest_score = candidate_score
                    gbest = pbest[candidate_idx].copy()
            history.append(gbest_score)

        _, downstream_final = evaluate(gbest.reshape(1, -1))
        return gbest, downstream_final[0], gbest_score, history
