"""Design optimization and parameter sweep tools for automated simulation campaigns."""

from __future__ import annotations

import copy
import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Parameter:
    """A single parameter that can be varied in optimization."""

    name: str
    min_value: float
    max_value: float
    default_value: Optional[float] = None
    step: Optional[float] = None  # For discrete steps
    log_scale: bool = False  # Use logarithmic scaling
    description: str = ""

    def sample_uniform(self, rng: Optional[np.random.Generator] = None) -> float:
        """Sample a random value from the parameter range."""
        rng = rng or np.random.default_rng()
        if self.log_scale:
            log_min = np.log10(max(self.min_value, 1e-20))
            log_max = np.log10(max(self.max_value, 1e-20))
            return float(10 ** rng.uniform(log_min, log_max))
        val = float(rng.uniform(self.min_value, self.max_value))
        if self.step:
            val = round(val / self.step) * self.step
        return val

    def linspace(self, n: int) -> list[float]:
        """Return n evenly spaced values."""
        if self.log_scale:
            return list(np.logspace(
                np.log10(max(self.min_value, 1e-20)),
                np.log10(max(self.max_value, 1e-20)),
                n,
            ))
        return list(np.linspace(self.min_value, self.max_value, n))


@dataclass
class ParameterSpace:
    """Defines the multi-dimensional parameter space for optimization."""

    parameters: list[Parameter] = field(default_factory=list)

    def add(
        self,
        name: str,
        min_value: float,
        max_value: float,
        default_value: Optional[float] = None,
        step: Optional[float] = None,
        log_scale: bool = False,
        description: str = "",
    ) -> "ParameterSpace":
        """Add a parameter to the space."""
        self.parameters.append(Parameter(
            name=name,
            min_value=min_value,
            max_value=max_value,
            default_value=default_value,
            step=step,
            log_scale=log_scale,
            description=description,
        ))
        return self

    @property
    def n_dims(self) -> int:
        return len(self.parameters)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def bounds(self) -> list[tuple[float, float]]:
        return [(p.min_value, p.max_value) for p in self.parameters]

    def sample_random(self, n: int = 1, seed: Optional[int] = None) -> list[dict[str, float]]:
        """Generate n random parameter combinations."""
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(n):
            sample = {p.name: p.sample_uniform(rng) for p in self.parameters}
            samples.append(sample)
        return samples

    def grid(self, n_per_dim: int = 5) -> list[dict[str, float]]:
        """Generate a grid of parameter combinations."""
        import itertools

        per_dim = [p.linspace(n_per_dim) for p in self.parameters]
        combos = list(itertools.product(*per_dim))
        return [
            {p.name: v for p, v in zip(self.parameters, combo)}
            for combo in combos
        ]

    def latin_hypercube(self, n: int, seed: Optional[int] = None) -> list[dict[str, float]]:
        """Generate Latin Hypercube samples for space-filling design."""
        rng = np.random.default_rng(seed)
        d = self.n_dims
        samples = np.zeros((n, d))

        for j in range(d):
            perm = rng.permutation(n)
            samples[:, j] = (perm + rng.random(n)) / n

        # Scale to parameter ranges
        results = []
        for i in range(n):
            sample = {}
            for j, p in enumerate(self.parameters):
                if p.log_scale:
                    log_min = np.log10(max(p.min_value, 1e-20))
                    log_max = np.log10(max(p.max_value, 1e-20))
                    val = 10 ** (log_min + samples[i, j] * (log_max - log_min))
                else:
                    val = p.min_value + samples[i, j] * (p.max_value - p.min_value)
                if p.step:
                    val = round(val / p.step) * p.step
                sample[p.name] = float(val)
            results.append(sample)
        return results


@dataclass
class StudyResult:
    """Result from a single simulation run in a parameter study."""

    parameters: dict[str, float]
    metrics: dict[str, Any]
    case_dir: str
    success: bool = True
    error_message: str = ""
    wall_time: float = 0.0


class DesignOptimizer:
    """Orchestrates parameter studies and design optimization.

    Supports:
    - Grid search
    - Random search
    - Latin Hypercube sampling
    - Bayesian optimization (via optuna)
    - Custom objective functions

    Usage:
        optimizer = DesignOptimizer(
            base_case=case_builder,
            parameter_space=param_space,
            objective_fn=lambda metrics: metrics["cd_mean"],
            output_dir="./optimization_runs",
        )
        optimizer.run_study(n_trials=50, method="bayesian")
        best = optimizer.best_result
    """

    def __init__(
        self,
        base_case,  # CaseBuilder instance
        parameter_space: ParameterSpace,
        objective_fn: Callable[[dict], float],
        output_dir: str | Path = "./optimization",
        apply_params_fn: Optional[Callable] = None,
        minimize: bool = True,
    ):
        self.base_case = base_case
        self.parameter_space = parameter_space
        self.objective_fn = objective_fn
        self.output_dir = Path(output_dir)
        self.apply_params_fn = apply_params_fn or self._default_apply_params
        self.minimize = minimize

        self.results: list[StudyResult] = []
        self._study_log_path = self.output_dir / "study_log.csv"

    def _default_apply_params(self, case_builder, params: dict):
        """Default parameter application: maps known names to case properties."""
        for name, value in params.items():
            # Velocity magnitude
            if name == "inlet_velocity":
                for bc in case_builder.boundaries:
                    if bc.boundary_type.value.startswith("inlet"):
                        if bc.velocity:
                            # Scale existing direction
                            v = np.array(bc.velocity)
                            mag = np.linalg.norm(v)
                            if mag > 0:
                                bc.velocity = tuple(v / mag * value)
                            else:
                                bc.velocity = (value, 0, 0)

            # Viscosity
            elif name == "kinematic_viscosity":
                case_builder.solver_config.kinematic_viscosity = value

            # Turbulence intensity
            elif name == "turbulent_intensity":
                for bc in case_builder.boundaries:
                    if bc.boundary_type.value.startswith("inlet"):
                        bc.turbulent_intensity = value

            # Mesh refinement
            elif name == "mesh_refinement":
                level = int(round(value))
                case_builder.mesh_config.surface_refinement_min = max(1, level - 1)
                case_builder.mesh_config.surface_refinement_max = level

            # End time
            elif name == "end_time":
                case_builder.solver_config.end_time = value

            # Relaxation
            elif name == "p_relaxation":
                case_builder.solver_config.p_relaxation = value
            elif name == "u_relaxation":
                case_builder.solver_config.u_relaxation = value

    def run_single(self, params: dict, run_id: str = "run") -> StudyResult:
        """Run a single simulation with given parameters."""
        from pyopenfoam.case import CaseBuilder
        from pyopenfoam.runner import SimulationRunner
        from pyopenfoam.postprocess import ResultsProcessor

        case = copy.deepcopy(self.base_case)
        case.name = run_id

        # Apply parameters
        self.apply_params_fn(case, params)

        # Build case
        case_dir = case.build(self.output_dir)
        start_time = time.time()

        try:
            # Run simulation
            runner = SimulationRunner(case_dir)
            runner.run_full()

            # Extract metrics
            processor = ResultsProcessor(case_dir)
            metrics = processor.extract_metrics()

            result = StudyResult(
                parameters=params,
                metrics=metrics,
                case_dir=str(case_dir),
                success=True,
                wall_time=time.time() - start_time,
            )
        except Exception as e:
            logger.error(f"Simulation {run_id} failed: {e}")
            result = StudyResult(
                parameters=params,
                metrics={},
                case_dir=str(case_dir),
                success=False,
                error_message=str(e),
                wall_time=time.time() - start_time,
            )

        self.results.append(result)
        self._log_result(result)
        return result

    def run_study(
        self,
        n_trials: int = 20,
        method: str = "latin_hypercube",
        seed: Optional[int] = None,
        n_parallel: int = 1,
    ) -> list[StudyResult]:
        """Run a parameter study with the specified sampling method.

        Methods:
            - grid: Full factorial grid
            - random: Random sampling
            - latin_hypercube: Space-filling Latin Hypercube
            - bayesian: Bayesian optimization via Optuna
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._init_log()

        if method == "bayesian":
            return self._run_bayesian(n_trials, seed)
        elif method == "grid":
            n_per_dim = max(2, int(round(n_trials ** (1.0 / self.parameter_space.n_dims))))
            samples = self.parameter_space.grid(n_per_dim)[:n_trials]
        elif method == "random":
            samples = self.parameter_space.sample_random(n_trials, seed)
        elif method == "latin_hypercube":
            samples = self.parameter_space.latin_hypercube(n_trials, seed)
        else:
            raise ValueError(f"Unknown method: {method}")

        logger.info(f"Running {len(samples)} simulations with method={method}")

        if n_parallel > 1:
            return self._run_parallel(samples, n_parallel)

        results = []
        for i, params in enumerate(samples):
            run_id = f"run_{i:04d}"
            logger.info(f"[{i+1}/{len(samples)}] Running {run_id} with params: {params}")
            result = self.run_single(params, run_id)
            results.append(result)

        return results

    def _run_bayesian(self, n_trials: int, seed: Optional[int] = None) -> list[StudyResult]:
        """Run Bayesian optimization using Optuna."""
        try:
            import optuna
        except ImportError:
            raise ImportError("Optuna is required for Bayesian optimization: pip install optuna")

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {}
            for p in self.parameter_space.parameters:
                if p.step:
                    params[p.name] = trial.suggest_float(
                        p.name, p.min_value, p.max_value, step=p.step
                    )
                elif p.log_scale:
                    params[p.name] = trial.suggest_float(
                        p.name, p.min_value, p.max_value, log=True
                    )
                else:
                    params[p.name] = trial.suggest_float(
                        p.name, p.min_value, p.max_value
                    )

            run_id = f"trial_{trial.number:04d}"
            result = self.run_single(params, run_id)

            if not result.success:
                return float("inf") if self.minimize else float("-inf")

            return self.objective_fn(result.metrics)

        direction = "minimize" if self.minimize else "maximize"
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction=direction, sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        logger.info(f"Best trial: {study.best_trial.params}")
        logger.info(f"Best value: {study.best_value}")

        return self.results

    def _run_parallel(self, samples: list[dict], n_parallel: int) -> list[StudyResult]:
        """Run simulations in parallel using multiprocessing."""
        import concurrent.futures

        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_parallel) as executor:
            futures = {}
            for i, params in enumerate(samples):
                run_id = f"run_{i:04d}"
                future = executor.submit(self.run_single, params, run_id)
                futures[future] = (i, run_id)

            for future in concurrent.futures.as_completed(futures):
                i, run_id = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info(f"Completed {run_id}")
                except Exception as e:
                    logger.error(f"Failed {run_id}: {e}")

        return sorted(results, key=lambda r: r.case_dir)

    @property
    def best_result(self) -> Optional[StudyResult]:
        """Return the best result based on the objective function."""
        successful = [r for r in self.results if r.success and r.metrics]
        if not successful:
            return None

        scores = []
        for r in successful:
            try:
                score = self.objective_fn(r.metrics)
                scores.append((score, r))
            except (KeyError, TypeError):
                continue

        if not scores:
            return None

        if self.minimize:
            return min(scores, key=lambda x: x[0])[1]
        return max(scores, key=lambda x: x[0])[1]

    def get_results_dataframe(self):
        """Return results as a pandas DataFrame."""
        import pandas as pd

        rows = []
        for r in self.results:
            row = dict(r.parameters)
            row.update(r.metrics)
            row["success"] = r.success
            row["wall_time"] = r.wall_time
            row["case_dir"] = r.case_dir
            rows.append(row)
        return pd.DataFrame(rows)

    def export_results(self, output_path: Optional[str | Path] = None, format: str = "csv") -> Path:
        """Export study results to file."""
        if output_path is None:
            output_path = self.output_dir / f"results.{format}"
        output_path = Path(output_path)

        if format == "csv":
            df = self.get_results_dataframe()
            df.to_csv(output_path, index=False)
        elif format == "json":
            data = [
                {
                    "parameters": r.parameters,
                    "metrics": r.metrics,
                    "success": r.success,
                    "wall_time": r.wall_time,
                    "case_dir": r.case_dir,
                    "error": r.error_message,
                }
                for r in self.results
            ]
            output_path.write_text(json.dumps(data, indent=2, default=str))
        else:
            raise ValueError(f"Unknown format: {format}")

        return output_path

    def _init_log(self):
        """Initialize the study log CSV."""
        self._study_log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._study_log_path.exists():
            with open(self._study_log_path, "w", newline="") as f:
                writer = csv.writer(f)
                headers = (
                    ["run_id", "success", "wall_time"]
                    + self.parameter_space.names
                    + ["objective_value"]
                )
                writer.writerow(headers)

    def _log_result(self, result: StudyResult):
        """Append a result to the study log."""
        try:
            obj_value = self.objective_fn(result.metrics) if result.success and result.metrics else None
        except (KeyError, TypeError):
            obj_value = None

        with open(self._study_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            row = (
                [result.case_dir, result.success, result.wall_time]
                + [result.parameters.get(n, "") for n in self.parameter_space.names]
                + [obj_value]
            )
            writer.writerow(row)

    def generate_report(self, output_path: Optional[str | Path] = None) -> Path:
        """Generate an HTML report of the optimization study."""
        if output_path is None:
            output_path = self.output_dir / "report.html"
        output_path = Path(output_path)

        df = self.get_results_dataframe()
        successful = df[df["success"]]

        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Optimization Study Report</title>
    <style>
        body {{ font-family: sans-serif; margin: 40px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: right; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .summary {{ background: #f9f9f9; padding: 20px; border-radius: 8px; margin: 20px 0; }}
        h1, h2, h3 {{ color: #333; }}
    </style>
</head>
<body>
    <h1>Optimization Study Report</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p>Total runs: {len(self.results)}</p>
        <p>Successful: {len(successful)}</p>
        <p>Failed: {len(self.results) - len(successful)}</p>
"""
        best = self.best_result
        if best:
            html += f"""        <p>Best parameters: {json.dumps(best.parameters, indent=2)}</p>
        <p>Best objective: {self.objective_fn(best.metrics):.6f}</p>
"""
        html += """    </div>

    <h2>Results Table</h2>
"""
        html += df.to_html(classes="results", index=False)
        html += """
</body>
</html>"""

        output_path.write_text(html)
        return output_path
