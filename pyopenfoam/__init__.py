"""PyOpenFOAM - Cross-platform OpenFOAM simulation tools with acceleration and design optimization."""

__version__ = "0.1.0"

from pyopenfoam.case import CaseBuilder, SimulationType
from pyopenfoam.stl_utils import STLModel
from pyopenfoam.boundaries import BoundaryCondition, BoundaryType
from pyopenfoam.mesh import MeshConfig
from pyopenfoam.solvers import SolverConfig, SolverPreset
from pyopenfoam.gpu import GPUConfig, GPUBackend
from pyopenfoam.runner import SimulationRunner
from pyopenfoam.postprocess import ResultsProcessor
from pyopenfoam.optimization import DesignOptimizer, ParameterSpace
from pyopenfoam.platform import PlatformInfo, get_platform_info

__all__ = [
    "CaseBuilder",
    "SimulationType",
    "STLModel",
    "BoundaryCondition",
    "BoundaryType",
    "MeshConfig",
    "SolverConfig",
    "SolverPreset",
    "GPUConfig",
    "GPUBackend",
    "SimulationRunner",
    "ResultsProcessor",
    "DesignOptimizer",
    "ParameterSpace",
    "PlatformInfo",
    "get_platform_info",
]
