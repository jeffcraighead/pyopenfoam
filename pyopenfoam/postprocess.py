"""Post-processing, visualization, and data extraction from OpenFOAM results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class FieldStats:
    """Statistics for a field variable."""

    name: str
    min_value: float
    max_value: float
    mean_value: float
    std_value: float
    is_vector: bool = False


@dataclass
class ForceData:
    """Force coefficient data."""

    time: list[float]
    cd: list[float]  # drag coefficient
    cl: list[float]  # lift coefficient
    cm: list[float]  # moment coefficient


class ResultsProcessor:
    """Process and visualize OpenFOAM simulation results.

    Supports reading native OpenFOAM format and VTK-converted results.
    Provides data extraction for automated optimization pipelines.
    """

    def __init__(self, case_dir: str | Path):
        self.case_dir = Path(case_dir)
        if not self.case_dir.exists():
            raise FileNotFoundError(f"Case directory not found: {self.case_dir}")
        self._time_dirs: Optional[list[float]] = None
        self._vtk_mesh = None

    @property
    def time_steps(self) -> list[float]:
        """Return available time step values."""
        if self._time_dirs is None:
            self._time_dirs = []
            for d in self.case_dir.iterdir():
                if d.is_dir():
                    try:
                        t = float(d.name)
                        # Verify it contains field files (not just processor dirs)
                        if any(f.is_file() for f in d.iterdir()):
                            self._time_dirs.append(t)
                    except ValueError:
                        continue
            self._time_dirs.sort()
        return self._time_dirs

    @property
    def latest_time(self) -> Optional[float]:
        """Return the latest time step value."""
        steps = self.time_steps
        return steps[-1] if steps else None

    @property
    def available_fields(self) -> list[str]:
        """Return field names available at the latest time step."""
        t = self.latest_time
        if t is None:
            return []
        time_dir = self.case_dir / str(int(t) if t == int(t) else t)
        if not time_dir.exists():
            # Try exact float representation
            for d in self.case_dir.iterdir():
                try:
                    if float(d.name) == t:
                        time_dir = d
                        break
                except ValueError:
                    continue
        if not time_dir.exists():
            return []
        return [f.name for f in time_dir.iterdir() if f.is_file() and not f.name.startswith(".")]

    def read_field_native(self, field_name: str, time_step: Optional[float] = None) -> np.ndarray:
        """Read a field from native OpenFOAM format into a numpy array.

        Returns vector fields as (N, 3) and scalar fields as (N,).
        """
        if time_step is None:
            time_step = self.latest_time
        if time_step is None:
            raise ValueError("No time steps available")

        time_str = str(int(time_step) if time_step == int(time_step) else time_step)
        field_path = self.case_dir / time_str / field_name
        if not field_path.exists():
            raise FileNotFoundError(f"Field file not found: {field_path}")

        content = field_path.read_text()
        return self._parse_openfoam_field(content)

    def _parse_openfoam_field(self, content: str) -> np.ndarray:
        """Parse an OpenFOAM field file into numpy array."""
        # Detect if vector or scalar
        is_vector = "volVectorField" in content

        # Find the internalField data
        # Match "nonuniform List<...> N (" pattern
        pattern = r"internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\("
        match = re.search(pattern, content)
        if match:
            n_values = int(match.group(1))
            # Find the data block
            start = match.end()
            end = content.index(")", start)
            data_block = content[start:end]

            if is_vector:
                # Parse vectors like (1.5 0.2 0)
                vectors = re.findall(r"\(([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\)", data_block)
                return np.array([[float(x), float(y), float(z)] for x, y, z in vectors])
            else:
                # Parse scalars
                values = re.findall(r"([\d.eE+-]+)", data_block)
                return np.array([float(v) for v in values[:n_values]])

        # Handle uniform fields
        uniform_match = re.search(r"internalField\s+uniform\s+(.+?)\s*;", content)
        if uniform_match:
            val_str = uniform_match.group(1).strip()
            if val_str.startswith("("):
                # Vector
                components = re.findall(r"([\d.eE+-]+)", val_str)
                return np.array([[float(c) for c in components]])
            else:
                return np.array([float(val_str)])

        raise ValueError("Could not parse field data")

    def get_field_stats(self, field_name: str, time_step: Optional[float] = None) -> FieldStats:
        """Get statistics for a field."""
        data = self.read_field_native(field_name, time_step)
        is_vector = data.ndim > 1 and data.shape[1] > 1

        if is_vector:
            magnitudes = np.linalg.norm(data, axis=1)
            return FieldStats(
                name=field_name,
                min_value=float(np.min(magnitudes)),
                max_value=float(np.max(magnitudes)),
                mean_value=float(np.mean(magnitudes)),
                std_value=float(np.std(magnitudes)),
                is_vector=True,
            )
        return FieldStats(
            name=field_name,
            min_value=float(np.min(data)),
            max_value=float(np.max(data)),
            mean_value=float(np.mean(data)),
            std_value=float(np.std(data)),
            is_vector=False,
        )

    def get_all_field_stats(self, time_step: Optional[float] = None) -> dict[str, FieldStats]:
        """Get statistics for all available fields."""
        stats = {}
        for field_name in self.available_fields:
            try:
                stats[field_name] = self.get_field_stats(field_name, time_step)
            except (ValueError, FileNotFoundError):
                continue
        return stats

    def read_residuals_from_log(self, log_file: Optional[str] = None) -> dict[str, list[float]]:
        """Parse solver log to extract residual history."""
        if log_file is None:
            log_files = sorted(self.case_dir.glob("log.*"))
            if not log_files:
                return {}
            log_file = str(log_files[-1])

        content = Path(log_file).read_text()
        residuals: dict[str, list[float]] = {}

        for match in re.finditer(
            r"Solving for (\w+),.*Initial residual = ([\d.eE+-]+)", content
        ):
            field_name = match.group(1)
            value = float(match.group(2))
            residuals.setdefault(field_name, []).append(value)

        return residuals

    def read_force_coefficients(self) -> Optional[ForceData]:
        """Read force coefficient data from postProcessing directory."""
        post_dir = self.case_dir / "postProcessing" / "forceCoeffs"
        if not post_dir.exists():
            # Try other common names
            for name in ("forceCoeffs", "forces", "forceCoeffs1"):
                alt = self.case_dir / "postProcessing" / name
                if alt.exists():
                    post_dir = alt
                    break
            else:
                return None

        # Find the latest time directory
        time_dirs = sorted(post_dir.iterdir(), key=lambda p: float(p.name) if p.is_dir() else 0)
        if not time_dirs:
            return None

        coeff_file = time_dirs[-1] / "coefficient.dat"
        if not coeff_file.exists():
            coeff_file = time_dirs[-1] / "forceCoeffs.dat"
        if not coeff_file.exists():
            return None

        times, cd, cl, cm = [], [], [], []
        for line in coeff_file.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 4:
                times.append(float(parts[0]))
                cd.append(float(parts[1]))
                cl.append(float(parts[2]))
                cm.append(float(parts[3]))

        return ForceData(time=times, cd=cd, cl=cl, cm=cm)

    def read_probe_data(self, probe_name: str = "probes") -> dict[str, np.ndarray]:
        """Read probe data from postProcessing."""
        probe_dir = self.case_dir / "postProcessing" / probe_name
        if not probe_dir.exists():
            return {}

        data = {}
        time_dirs = sorted(probe_dir.iterdir())
        for td in time_dirs:
            if td.is_dir():
                for f in td.iterdir():
                    if f.is_file():
                        content = f.read_text()
                        values = []
                        for line in content.splitlines():
                            if line.startswith("#") or not line.strip():
                                continue
                            values.append([float(v) for v in line.split()])
                        if values:
                            data[f.name] = np.array(values)
        return data

    def compute_surface_integral(
        self, field_name: str, patch_name: str, time_step: Optional[float] = None
    ) -> float:
        """Compute integral of a field over a boundary patch.

        Useful for computing mass flow rates, heat flux, etc.
        """
        # This requires VTK/PyVista for proper surface integration
        mesh = self._load_vtk_mesh(time_step)
        if mesh is None:
            raise RuntimeError("VTK conversion required. Run foamToVTK first.")

        import pyvista as pv

        # Extract boundary patch
        if hasattr(mesh, "extract_surface"):
            surface = mesh.extract_surface()
            if field_name in surface.array_names:
                return float(np.sum(surface[field_name] * surface.compute_normals()["Normals"]))

        raise ValueError(f"Cannot compute surface integral for {field_name} on {patch_name}")

    def _load_vtk_mesh(self, time_step: Optional[float] = None):
        """Load VTK mesh from case directory."""
        vtk_dir = self.case_dir / "VTK"
        if not vtk_dir.exists():
            return None

        try:
            import pyvista as pv
        except ImportError:
            return None

        vtk_files = sorted(vtk_dir.glob("*.vtk")) + sorted(vtk_dir.glob("*.vtu"))
        if not vtk_files:
            return None

        if time_step is not None:
            # Try to find the specific time step
            time_str = str(int(time_step) if time_step == int(time_step) else time_step)
            for f in vtk_files:
                if time_str in f.stem:
                    return pv.read(str(f))

        # Return latest
        return pv.read(str(vtk_files[-1]))

    def generate_residual_plot(self, output_path: Optional[str | Path] = None) -> Optional[Path]:
        """Generate a residual convergence plot."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        residuals = self.read_residuals_from_log()
        if not residuals:
            return None

        fig, ax = plt.subplots(figsize=(10, 6))
        for field_name, values in residuals.items():
            ax.semilogy(values, label=field_name, linewidth=1)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Initial Residual")
        ax.set_title("Residual Convergence")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if output_path is None:
            output_path = self.case_dir / "residuals.png"
        output_path = Path(output_path)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def generate_field_plot(
        self,
        field_name: str,
        plane_normal: str = "z",
        plane_origin: Optional[tuple[float, float, float]] = None,
        output_path: Optional[str | Path] = None,
        time_step: Optional[float] = None,
    ) -> Optional[Path]:
        """Generate a 2D slice plot of a field.

        Requires VTK-converted results.
        """
        mesh = self._load_vtk_mesh(time_step)
        if mesh is None:
            return None

        try:
            import pyvista as pv

            pv.OFF_SCREEN = True

            if plane_origin is None:
                plane_origin = tuple(mesh.center)

            sliced = mesh.slice(normal=plane_normal, origin=plane_origin)
            if sliced.n_points == 0:
                return None

            plotter = pv.Plotter(off_screen=True, window_size=[1200, 800])
            if field_name in sliced.array_names:
                plotter.add_mesh(sliced, scalars=field_name, cmap="coolwarm", show_edges=False)
            else:
                plotter.add_mesh(sliced, color="lightblue", show_edges=True)
            plotter.add_axes()

            if output_path is None:
                output_path = self.case_dir / f"{field_name}_slice.png"
            output_path = Path(output_path)
            plotter.screenshot(str(output_path))
            plotter.close()
            return output_path
        except Exception as e:
            return None

    def extract_metrics(self) -> dict:
        """Extract key simulation metrics for optimization/analysis.

        Returns a dict of computed metrics suitable for passing to an optimizer.
        """
        metrics = {
            "time_steps": len(self.time_steps),
            "latest_time": self.latest_time,
        }

        # Field statistics
        try:
            all_stats = self.get_all_field_stats()
            for name, stats in all_stats.items():
                metrics[f"{name}_min"] = stats.min_value
                metrics[f"{name}_max"] = stats.max_value
                metrics[f"{name}_mean"] = stats.mean_value
        except Exception:
            pass

        # Force coefficients
        forces = self.read_force_coefficients()
        if forces and forces.cd:
            metrics["cd_final"] = forces.cd[-1]
            metrics["cl_final"] = forces.cl[-1]
            metrics["cm_final"] = forces.cm[-1]
            metrics["cd_mean"] = float(np.mean(forces.cd[-100:]))  # Last 100 steps
            metrics["cl_mean"] = float(np.mean(forces.cl[-100:]))

        # Convergence quality
        residuals = self.read_residuals_from_log()
        if residuals:
            for field_name, values in residuals.items():
                if values:
                    metrics[f"residual_{field_name}_final"] = values[-1]
                    metrics[f"residual_{field_name}_converged"] = values[-1] < 1e-4

        return metrics

    def get_viewer_data(self, field_name: str = "p", time_step: Optional[float] = None) -> dict:
        """Get data formatted for the Three.js web viewer."""
        mesh = self._load_vtk_mesh(time_step)
        if mesh is None:
            return {"error": "VTK data not available. Run foamToVTK first."}

        try:
            surface = mesh.extract_surface()

            data = {
                "vertices": surface.points.flatten().tolist(),
                "faces": surface.faces.reshape(-1, 4)[:, 1:].flatten().tolist() if hasattr(surface, 'faces') else [],
                "bounds": {
                    "min": surface.bounds[::2],
                    "max": surface.bounds[1::2],
                },
            }

            if field_name in surface.array_names:
                field_data = surface[field_name]
                if field_data.ndim > 1:
                    # Vector field - compute magnitude
                    magnitude = np.linalg.norm(field_data, axis=1)
                    data["field_values"] = magnitude.tolist()
                    data["field_name"] = f"|{field_name}|"
                else:
                    data["field_values"] = field_data.tolist()
                    data["field_name"] = field_name
                data["field_min"] = float(np.min(data["field_values"]))
                data["field_max"] = float(np.max(data["field_values"]))

            return data
        except Exception as e:
            return {"error": str(e)}

    def to_dict(self) -> dict:
        """Serialize results summary for API."""
        return {
            "case_dir": str(self.case_dir),
            "time_steps": self.time_steps,
            "latest_time": self.latest_time,
            "available_fields": self.available_fields,
            "metrics": self.extract_metrics(),
        }
