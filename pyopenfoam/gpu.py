"""GPU acceleration configuration for OpenFOAM solvers."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class GPUBackend(str, Enum):
    """Supported GPU acceleration backends."""

    NONE = "none"
    AMGX = "amgx"           # NVIDIA AmgX via amgx4Foam
    PETSC_CUDA = "petsc_cuda"  # PETSc with CUDA backend
    PETSC_HIP = "petsc_hip"    # PETSc with HIP backend (AMD)
    GINKGO = "ginkgo"          # Ginkgo via OGL
    ACCELERATE = "accelerate"  # Apple Accelerate framework (CPU-optimized)


@dataclass
class GPUConfig:
    """GPU acceleration configuration.

    Controls which GPU backend to use and how to configure the GPU-accelerated
    linear solvers for the pressure equation (the main bottleneck).

    On macOS Apple Silicon, the ACCELERATE backend uses the Apple Accelerate
    framework (vecLib) for optimized CPU BLAS/LAPACK/sparse operations.
    """

    enabled: bool = False
    backend: GPUBackend = GPUBackend.NONE
    device_id: int = 0

    # AmgX settings
    amgx_config_file: Optional[str] = None
    amgx_solver: str = "PCG"
    amgx_preconditioner: str = "AMG"
    amgx_max_iterations: int = 500
    amgx_tolerance: float = 1e-7

    # PETSc settings
    petsc_ksp_type: str = "cg"
    petsc_pc_type: str = "gamg"
    petsc_options: Optional[str] = None

    # Ginkgo settings
    ginkgo_solver: str = "cg"
    ginkgo_preconditioner: str = "jacobi"

    # Apple Accelerate settings
    accelerate_threads: Optional[int] = None  # None = auto-detect

    # Cache AmgX setup across solves (significant speedup)
    amgx_cache_enabled: bool = True

    @classmethod
    def auto_detect(cls) -> "GPUConfig":
        """Detect available GPU backends and return optimal config."""
        from pyopenfoam.platform import get_platform_info, Platform

        config = cls()
        info = get_platform_info()

        # macOS: Use Accelerate framework (CPU-optimized BLAS/sparse)
        if info.platform == Platform.MACOS:
            config.enabled = True
            config.backend = GPUBackend.ACCELERATE
            if info.is_apple_silicon:
                # Use performance cores only
                from pyopenfoam.platform import get_recommended_processors
                config.accelerate_threads = get_recommended_processors()
            else:
                config.accelerate_threads = max(1, (os.cpu_count() or 1) - 1)
            return config

        # Check for NVIDIA GPU
        if shutil.which("nvidia-smi"):
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode == 0 and result.stdout.strip():
                    config.enabled = True
                    # Prefer AmgX for NVIDIA GPUs
                    if _check_library("libamgx4Foam"):
                        config.backend = GPUBackend.AMGX
                    elif _check_library("libpetsc4Foam"):
                        config.backend = GPUBackend.PETSC_CUDA
                    else:
                        config.enabled = False
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass

        # Check for AMD GPU (ROCm)
        if not config.enabled and shutil.which("rocm-smi"):
            try:
                result = subprocess.run(
                    ["rocm-smi", "--showproductname"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode == 0:
                    config.enabled = True
                    config.backend = GPUBackend.PETSC_HIP
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass

        return config

    def get_required_libs(self) -> list[str]:
        """Return shared library names to load in fvSolution."""
        if not self.enabled:
            return []
        if self.backend == GPUBackend.ACCELERATE:
            return []  # No OpenFOAM lib overrides needed; uses system vecLib
        if self.backend == GPUBackend.AMGX:
            from pyopenfoam.platform import get_platform_info
            suffix = get_platform_info().lib_suffix
            return [f"libamgx4Foam{suffix}", f"libFOAM2CSR{suffix}"]
        if self.backend in (GPUBackend.PETSC_CUDA, GPUBackend.PETSC_HIP):
            from pyopenfoam.platform import get_platform_info
            suffix = get_platform_info().lib_suffix
            return [f"libpetsc4Foam{suffix}"]
        if self.backend == GPUBackend.GINKGO:
            from pyopenfoam.platform import get_platform_info
            suffix = get_platform_info().lib_suffix
            return [f"libOGL{suffix}"]
        return []

    def get_pressure_solver_block(self) -> str:
        """Generate the fvSolution pressure solver block for GPU acceleration."""
        if not self.enabled:
            return _default_pressure_solver()

        if self.backend == GPUBackend.ACCELERATE:
            # Use standard GAMG solver; Accelerate optimizes underlying BLAS
            return _default_pressure_solver()
        if self.backend == GPUBackend.AMGX:
            return self._amgx_pressure_solver()
        if self.backend in (GPUBackend.PETSC_CUDA, GPUBackend.PETSC_HIP):
            return self._petsc_pressure_solver()
        if self.backend == GPUBackend.GINKGO:
            return self._ginkgo_pressure_solver()

        return _default_pressure_solver()

    def _amgx_pressure_solver(self) -> str:
        config_ref = f'"{self.amgx_config_file}"' if self.amgx_config_file else '"system/amgx_config.json"'
        return f"""    p
    {{
        solver          amgx;
        amgxConfigFile  {config_ref};
        tolerance       {self.amgx_tolerance};
        relTol          0.01;
        maxIter         {self.amgx_max_iterations};
    }}

    pFinal
    {{
        $p;
        relTol          0;
    }}"""

    def _petsc_pressure_solver(self) -> str:
        opts = self.petsc_options or f"-ksp_type {self.petsc_ksp_type} -pc_type {self.petsc_pc_type}"
        return f"""    p
    {{
        solver          petsc;
        petscOptions    "{opts}";
        tolerance       1e-7;
        relTol          0.01;
    }}

    pFinal
    {{
        $p;
        relTol          0;
    }}"""

    def _ginkgo_pressure_solver(self) -> str:
        return f"""    p
    {{
        solver          GKOCG;
        preconditioner  GKOJacobi;
        tolerance       1e-7;
        relTol          0.01;
        maxIter         500;
    }}

    pFinal
    {{
        $p;
        relTol          0;
    }}"""

    def generate_amgx_config(self) -> str:
        """Generate AmgX JSON configuration file."""
        return f"""{{
    "config_version": 2,
    "determinism_flag": 0,
    "solver": {{
        "preconditioner": {{
            "print_grid_stats": 0,
            "algorithm": "AGGREGATION",
            "solver": "AMG",
            "smoother": {{
                "scope": "smoother",
                "solver": "BLOCK_JACOBI",
                "relaxation_factor": 0.8
            }},
            "print_vis_data": 0,
            "max_iters": 1,
            "monitor_residual": 0,
            "store_res_history": 0,
            "scope": "preconditioner",
            "max_levels": 20,
            "cycle": "V"
        }},
        "solver": "{self.amgx_solver}",
        "print_solve_stats": 0,
        "obtain_timings": 0,
        "max_iters": {self.amgx_max_iterations},
        "monitor_residual": 1,
        "convergence": "RELATIVE_INI_CORE",
        "scope": "main",
        "tolerance": {self.amgx_tolerance},
        "norm": "L2"
    }}
}}"""

    def generate_env_setup(self) -> str:
        """Generate environment setup commands for the acceleration backend."""
        from pyopenfoam.platform import get_platform_info

        info = get_platform_info()
        shell_comment = "#!" + f"/bin/{info.shell}"
        lines = [shell_comment, "# Acceleration environment setup", ""]

        if self.backend == GPUBackend.ACCELERATE:
            threads = self.accelerate_threads or max(1, (os.cpu_count() or 1) - 1)
            lines.extend([
                "# Apple Accelerate framework (vecLib) CPU optimization",
                f"export VECLIB_MAXIMUM_THREADS={threads}",
                f"export OMP_NUM_THREADS={threads}",
                "# Accelerate provides optimized BLAS/LAPACK/sparse solvers",
                "# No additional library installation is needed on macOS",
            ])
        elif self.backend == GPUBackend.AMGX:
            lines.extend([
                "# AmgX requires CUDA and the amgx4Foam library",
                "export CUDA_VISIBLE_DEVICES=" + str(self.device_id),
                "# Ensure amgx4Foam is compiled and available in $FOAM_USER_LIBBIN",
                "# See: https://github.com/NVIDIA/amgx4foam",
            ])
        elif self.backend in (GPUBackend.PETSC_CUDA, GPUBackend.PETSC_HIP):
            lines.extend([
                "# PETSc GPU requires PETSc compiled with CUDA/HIP support",
                "export CUDA_VISIBLE_DEVICES=" + str(self.device_id),
                "# Ensure petsc4Foam is compiled against GPU-enabled PETSc",
                "# See: https://develop.openfoam.com/modules/external-solver",
            ])
        elif self.backend == GPUBackend.GINKGO:
            lines.extend([
                "# Ginkgo (OGL) requires Ginkgo library with GPU backend",
                "export CUDA_VISIBLE_DEVICES=" + str(self.device_id),
                "# See: https://github.com/ginkgo-project/ginkgo",
            ])

        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "backend": self.backend.value,
            "device_id": self.device_id,
        }


def _check_library(name: str) -> bool:
    """Check if an OpenFOAM shared library is available.

    Searches platform-appropriate paths and checks for both .so and .dylib.
    The name argument can omit the suffix (e.g. 'libamgx4Foam').
    """
    from pyopenfoam.platform import get_openfoam_library_paths, get_platform_info

    suffixes = [get_platform_info().lib_suffix]
    # Also check the other suffix as a fallback
    if suffixes[0] == ".so":
        suffixes.append(".dylib")
    else:
        suffixes.append(".so")

    # If name already has a suffix, search as-is plus alternate
    base_name = name
    for suf in (".so", ".dylib"):
        if name.endswith(suf):
            base_name = name[: -len(suf)]
            break

    for path in get_openfoam_library_paths():
        for suffix in suffixes:
            results = list(path.rglob(f"{base_name}{suffix}"))
            if results:
                return True
    return False


def _default_pressure_solver() -> str:
    return """    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
        nPreSweeps      0;
        nPostSweeps     2;
        cacheAgglomeration on;
        agglomerator    faceAreaPair;
        nCellsInCoarsestLevel 100;
        mergeLevels     1;
    }

    pFinal
    {
        $p;
        relTol          0;
    }"""
