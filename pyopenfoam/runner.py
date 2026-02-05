"""Simulation execution, monitoring, and management."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class SimulationStatus(str, Enum):
    PENDING = "pending"
    MESHING = "meshing"
    RUNNING = "running"
    CONVERGED = "converged"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ResidualData:
    """Parsed residual data from solver output."""

    time_step: int
    time: float
    residuals: dict[str, float]  # field_name -> residual value
    continuity_error: Optional[float] = None
    execution_time: Optional[float] = None


@dataclass
class SimulationProgress:
    """Current progress of a running simulation."""

    status: SimulationStatus
    current_time: float = 0.0
    end_time: float = 0.0
    progress_fraction: float = 0.0
    residuals: list[ResidualData] = field(default_factory=list)
    message: str = ""
    wall_time_seconds: float = 0.0
    mesh_cells: Optional[int] = None


class SimulationRunner:
    """Execute and monitor OpenFOAM simulations.

    Handles the full workflow: mesh generation -> solver execution -> monitoring.
    Supports both synchronous and async execution.
    """

    def __init__(
        self,
        case_dir: str | Path,
        openfoam_env: Optional[str] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[SimulationProgress], None]] = None,
    ):
        self.case_dir = Path(case_dir)
        self.openfoam_env = openfoam_env or self._detect_openfoam_env()
        self.log_callback = log_callback
        self.progress_callback = progress_callback

        self._process: Optional[subprocess.Popen] = None
        self._cancelled = False
        self._progress = SimulationProgress(status=SimulationStatus.PENDING)
        self._start_time: Optional[float] = None
        self._log_file: Optional[Path] = None

    def _detect_openfoam_env(self) -> str:
        """Detect OpenFOAM installation and return the env source command."""
        candidates = [
            "/opt/openfoam12/etc/bashrc",
            "/opt/openfoam11/etc/bashrc",
            "/opt/openfoam10/etc/bashrc",
            "/opt/openfoam/etc/bashrc",
            "/usr/lib/openfoam/openfoam/etc/bashrc",
            str(Path.home() / "OpenFOAM/OpenFOAM-12/etc/bashrc"),
            str(Path.home() / "OpenFOAM/OpenFOAM-v2312/etc/bashrc"),
            str(Path.home() / "OpenFOAM/OpenFOAM-v2406/etc/bashrc"),
        ]
        for candidate in candidates:
            if Path(candidate).exists():
                return f"source {candidate}"

        # Try to find via which
        if shutil.which("simpleFoam"):
            return ""  # OpenFOAM already in PATH

        return "source /opt/openfoam12/etc/bashrc"  # Fallback

    def _build_command(self, foam_cmd: str, *args: str) -> str:
        """Build a shell command with OpenFOAM environment."""
        env_prefix = f"{self.openfoam_env} && " if self.openfoam_env else ""
        cmd_args = " ".join(args)
        return f"bash -c '{env_prefix}{foam_cmd} {cmd_args}'"

    def _run_command(self, foam_cmd: str, *args: str, label: str = "") -> subprocess.CompletedProcess:
        """Run an OpenFOAM command synchronously."""
        env_prefix = f"{self.openfoam_env} && " if self.openfoam_env else ""
        cmd_args = " ".join(args)
        full_cmd = f"{env_prefix}{foam_cmd} {cmd_args}"

        self._log(f"[{label or foam_cmd}] Running: {foam_cmd} {cmd_args}")

        result = subprocess.run(
            ["bash", "-c", full_cmd],
            cwd=str(self.case_dir),
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self._log(f"[{label or foam_cmd}] FAILED (exit code {result.returncode})")
            self._log(f"STDERR: {result.stderr[-2000:]}")
            raise RuntimeError(
                f"{foam_cmd} failed with exit code {result.returncode}:\n{result.stderr[-2000:]}"
            )

        self._log(f"[{label or foam_cmd}] Completed successfully")
        return result

    def run_meshing(self) -> SimulationProgress:
        """Run the meshing pipeline: blockMesh -> surfaceFeatureExtract -> snappyHexMesh."""
        self._progress.status = SimulationStatus.MESHING
        self._notify_progress()

        # blockMesh
        if (self.case_dir / "system" / "blockMeshDict").exists():
            self._run_command("blockMesh", f"-case {self.case_dir}", label="blockMesh")

        # surfaceFeatureExtract
        if (self.case_dir / "system" / "surfaceFeatureExtractDict").exists():
            self._run_command(
                "surfaceFeatureExtract", f"-case {self.case_dir}",
                label="surfaceFeatureExtract",
            )

        # snappyHexMesh
        if (self.case_dir / "system" / "snappyHexMeshDict").exists():
            self._run_command(
                "snappyHexMesh", f"-case {self.case_dir} -overwrite",
                label="snappyHexMesh",
            )

        # Count mesh cells
        self._progress.mesh_cells = self._count_cells()
        self._log(f"Mesh generated: {self._progress.mesh_cells} cells")

        return self._progress

    def run_solver(self) -> SimulationProgress:
        """Run the main solver."""
        self._progress.status = SimulationStatus.RUNNING
        self._start_time = time.time()
        self._notify_progress()

        # Read solver name from controlDict
        solver_name = self._get_solver_name()

        # Optionally run potentialFoam for better initial conditions
        if solver_name not in ("potentialFoam",):
            try:
                self._run_command("potentialFoam", f"-case {self.case_dir}", label="potentialFoam")
            except RuntimeError:
                self._log("potentialFoam failed (non-critical), continuing...")

        # Read end time for progress tracking
        self._progress.end_time = self._get_end_time()

        # Determine if parallel
        n_procs = self._get_n_processors()
        if n_procs > 1:
            self._run_command("decomposePar", f"-case {self.case_dir}", label="decomposePar")
            self._run_solver_parallel(solver_name, n_procs)
            self._run_command("reconstructPar", f"-case {self.case_dir}", label="reconstructPar")
        else:
            self._run_solver_serial(solver_name)

        if self._cancelled:
            self._progress.status = SimulationStatus.CANCELLED
        else:
            self._progress.status = SimulationStatus.COMPLETED
            self._progress.progress_fraction = 1.0

        self._progress.wall_time_seconds = time.time() - self._start_time
        self._notify_progress()
        return self._progress

    def run_full(self) -> SimulationProgress:
        """Run the complete simulation pipeline: meshing + solving."""
        self.run_meshing()
        return self.run_solver()

    async def run_full_async(self) -> SimulationProgress:
        """Run the complete simulation pipeline asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.run_full)

    def cancel(self):
        """Cancel a running simulation."""
        self._cancelled = True
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._progress.status = SimulationStatus.CANCELLED
        self._notify_progress()

    def _run_solver_serial(self, solver_name: str):
        """Run solver in serial mode with live output parsing."""
        env_prefix = f"{self.openfoam_env} && " if self.openfoam_env else ""
        full_cmd = f"{env_prefix}{solver_name} -case {self.case_dir}"

        self._log_file = self.case_dir / f"log.{solver_name}"

        self._process = subprocess.Popen(
            ["bash", "-c", full_cmd],
            cwd=str(self.case_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        log_lines = []
        for line in self._process.stdout:
            if self._cancelled:
                self._process.terminate()
                break
            log_lines.append(line)
            self._parse_solver_output(line)

        self._process.wait()
        # Write log file
        self._log_file.write_text("".join(log_lines))

        if self._process.returncode != 0 and not self._cancelled:
            raise RuntimeError(
                f"{solver_name} failed with exit code {self._process.returncode}"
            )

    def _run_solver_parallel(self, solver_name: str, n_procs: int):
        """Run solver in parallel mode with mpirun."""
        env_prefix = f"{self.openfoam_env} && " if self.openfoam_env else ""
        full_cmd = (
            f"{env_prefix}mpirun -np {n_procs} {solver_name} "
            f"-case {self.case_dir} -parallel"
        )

        self._log_file = self.case_dir / f"log.{solver_name}"

        self._process = subprocess.Popen(
            ["bash", "-c", full_cmd],
            cwd=str(self.case_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        log_lines = []
        for line in self._process.stdout:
            if self._cancelled:
                self._process.terminate()
                break
            log_lines.append(line)
            self._parse_solver_output(line)

        self._process.wait()
        self._log_file.write_text("".join(log_lines))

        if self._process.returncode != 0 and not self._cancelled:
            raise RuntimeError(
                f"{solver_name} (parallel) failed with exit code {self._process.returncode}"
            )

    def _parse_solver_output(self, line: str):
        """Parse a line of solver output to extract residuals and progress."""
        line = line.strip()

        # Match time step lines like "Time = 100"
        time_match = re.match(r"^Time\s*=\s*([\d.eE+-]+)", line)
        if time_match:
            current_time = float(time_match.group(1))
            self._progress.current_time = current_time
            if self._progress.end_time > 0:
                self._progress.progress_fraction = min(
                    current_time / self._progress.end_time, 1.0
                )
            self._notify_progress()

        # Match residual lines like "Solving for Ux, Initial residual = 0.1, Final residual = 0.01"
        residual_match = re.match(
            r".*Solving for (\w+),.*Initial residual = ([\d.eE+-]+),.*Final residual = ([\d.eE+-]+)",
            line,
        )
        if residual_match:
            field_name = residual_match.group(1)
            initial = float(residual_match.group(2))
            final = float(residual_match.group(3))

            if not self._progress.residuals or (
                self._progress.residuals
                and self._progress.residuals[-1].time != self._progress.current_time
            ):
                self._progress.residuals.append(
                    ResidualData(
                        time_step=len(self._progress.residuals),
                        time=self._progress.current_time,
                        residuals={},
                    )
                )
            self._progress.residuals[-1].residuals[field_name] = initial

        # Match continuity errors
        cont_match = re.match(
            r".*continuity errors\s*:\s*sum local\s*=\s*([\d.eE+-]+)", line
        )
        if cont_match and self._progress.residuals:
            self._progress.residuals[-1].continuity_error = float(cont_match.group(1))

    def _get_solver_name(self) -> str:
        """Read the solver application name from controlDict."""
        control_dict = self.case_dir / "system" / "controlDict"
        content = control_dict.read_text()
        match = re.search(r"application\s+(\w+)\s*;", content)
        if match:
            return match.group(1)
        raise RuntimeError("Could not find 'application' in controlDict")

    def _get_end_time(self) -> float:
        """Read the end time from controlDict."""
        control_dict = self.case_dir / "system" / "controlDict"
        content = control_dict.read_text()
        match = re.search(r"endTime\s+([\d.eE+-]+)\s*;", content)
        if match:
            return float(match.group(1))
        return 0

    def _get_n_processors(self) -> int:
        """Read number of processors from decomposeParDict."""
        decompose_dict = self.case_dir / "system" / "decomposeParDict"
        if not decompose_dict.exists():
            return 1
        content = decompose_dict.read_text()
        match = re.search(r"numberOfSubdomains\s+(\d+)\s*;", content)
        if match:
            return int(match.group(1))
        return 1

    def _count_cells(self) -> Optional[int]:
        """Count mesh cells from checkMesh output or polyMesh files."""
        owner_file = self.case_dir / "constant" / "polyMesh" / "owner"
        if owner_file.exists():
            content = owner_file.read_text()
            # The number after "note" or in the header tells us cell count
            match = re.search(r"nCells:\s*(\d+)", content)
            if match:
                return int(match.group(1))
        return None

    def _log(self, message: str):
        logger.info(message)
        if self.log_callback:
            self.log_callback(message)

    def _notify_progress(self):
        if self.progress_callback:
            self.progress_callback(self._progress)

    def get_log(self) -> str:
        """Return the solver log content."""
        if self._log_file and self._log_file.exists():
            return self._log_file.read_text()
        # Try to find any log file
        logs = sorted(self.case_dir.glob("log.*"))
        if logs:
            return logs[-1].read_text()
        return ""

    def get_residual_history(self) -> dict[str, list[float]]:
        """Return residual history as {field_name: [values...]}."""
        history: dict[str, list[float]] = {}
        for rd in self._progress.residuals:
            for field_name, value in rd.residuals.items():
                history.setdefault(field_name, []).append(value)
        return history

    def convert_to_vtk(self) -> Path:
        """Convert results to VTK format for visualization."""
        self._run_command("foamToVTK", f"-case {self.case_dir}", label="foamToVTK")
        vtk_dir = self.case_dir / "VTK"
        if vtk_dir.exists():
            return vtk_dir
        raise RuntimeError("foamToVTK did not produce output")

    def export_results_zip(self, output_path: Optional[str | Path] = None) -> Path:
        """Package results into a ZIP file for download/transfer."""
        import zipfile

        if output_path is None:
            output_path = self.case_dir.parent / f"{self.case_dir.name}_results.zip"
        output_path = Path(output_path)

        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(self.case_dir):
                # Skip polyMesh internals for size
                root_path = Path(root)
                for f in files:
                    file_path = root_path / f
                    arcname = file_path.relative_to(self.case_dir.parent)
                    zf.write(file_path, arcname)

        return output_path
