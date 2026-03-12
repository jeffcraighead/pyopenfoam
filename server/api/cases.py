"""API routes for case configuration and generation."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from pyopenfoam.boundaries import BoundaryCondition, BoundaryType
from pyopenfoam.case import CaseBuilder, SimulationType
from pyopenfoam.gpu import GPUConfig, GPUBackend
from pyopenfoam.mesh import MeshConfig
from pyopenfoam.solvers import SolverConfig, SolverPreset, TurbulenceModel
from pyopenfoam.stl_utils import STLModel

router = APIRouter()

import tempfile
CASES_DIR = Path(tempfile.gettempdir()) / "pyopenfoam" / "cases"
CASES_DIR.mkdir(parents=True, exist_ok=True)

# In-memory case store
_cases: dict[str, dict] = {}


class BoundarySpec(BaseModel):
    patch_name: str
    boundary_type: str
    velocity: Optional[list[float]] = None
    pressure: Optional[float] = None
    temperature: Optional[float] = None
    mass_flow_rate: Optional[float] = None
    turbulent_intensity: Optional[float] = 0.05
    turbulent_length_scale: Optional[float] = None


class MeshSpec(BaseModel):
    domain_min: Optional[list[float]] = None
    domain_max: Optional[list[float]] = None
    cells: Optional[list[int]] = None
    surface_refinement_min: int = 2
    surface_refinement_max: int = 3
    n_surface_layers: int = 3
    add_layers: bool = True


class SolverSpec(BaseModel):
    preset: str = "steady_incompressible"
    turbulence_model: str = "kOmegaSST"
    kinematic_viscosity: float = 1.5e-5
    density: float = 1.225
    end_time: float = 1000
    delta_t: float = 1
    write_interval: float = 100
    n_processors: int = 1


class GPUSpec(BaseModel):
    enabled: bool = False
    backend: str = "none"
    device_id: int = 0


class CaseSpec(BaseModel):
    name: str
    model_id: Optional[str] = None
    simulation_type: str = "external_aerodynamics"
    boundaries: list[BoundarySpec] = []
    mesh: Optional[MeshSpec] = None
    solver: Optional[SolverSpec] = None
    gpu: Optional[GPUSpec] = None


@router.post("/create")
async def create_case(spec: CaseSpec):
    """Create and generate an OpenFOAM case from specification."""
    case_id = str(uuid.uuid4())[:8]

    # Load STL model if provided
    stl_model = None
    if spec.model_id:
        from server.api.models import _models
        if spec.model_id not in _models:
            raise HTTPException(status_code=404, detail="Model not found")
        stl_model = STLModel(_models[spec.model_id]["filepath"])

    # Build solver config
    solver_config = SolverConfig(
        preset=SolverPreset(spec.solver.preset if spec.solver else "steady_incompressible"),
        turbulence_model=TurbulenceModel(
            spec.solver.turbulence_model if spec.solver else "kOmegaSST"
        ),
    )
    if spec.solver:
        solver_config.kinematic_viscosity = spec.solver.kinematic_viscosity
        solver_config.density = spec.solver.density
        solver_config.end_time = spec.solver.end_time
        solver_config.delta_t = spec.solver.delta_t
        solver_config.write_interval = spec.solver.write_interval
        solver_config.n_processors = spec.solver.n_processors

    # Build mesh config
    mesh_config = None
    if spec.mesh:
        mesh_config = MeshConfig(
            surface_refinement_min=spec.mesh.surface_refinement_min,
            surface_refinement_max=spec.mesh.surface_refinement_max,
            n_surface_layers=spec.mesh.n_surface_layers,
            add_layers=spec.mesh.add_layers,
        )
        if spec.mesh.domain_min:
            mesh_config.domain_min = tuple(spec.mesh.domain_min)
        if spec.mesh.domain_max:
            mesh_config.domain_max = tuple(spec.mesh.domain_max)
        if spec.mesh.cells:
            mesh_config.cells_x, mesh_config.cells_y, mesh_config.cells_z = spec.mesh.cells

    # Build GPU config
    gpu_config = None
    if spec.gpu and spec.gpu.enabled:
        gpu_config = GPUConfig(
            enabled=True,
            backend=GPUBackend(spec.gpu.backend),
            device_id=spec.gpu.device_id,
        )

    # Create case builder
    builder = CaseBuilder(
        name=f"{case_id}_{spec.name}",
        stl_model=stl_model,
        simulation_type=SimulationType(spec.simulation_type),
        mesh_config=mesh_config,
        solver_config=solver_config,
        gpu_config=gpu_config,
    )

    # Add boundaries
    for bc_spec in spec.boundaries:
        bc = BoundaryCondition(
            patch_name=bc_spec.patch_name,
            boundary_type=BoundaryType(bc_spec.boundary_type),
            velocity=tuple(bc_spec.velocity) if bc_spec.velocity else None,
            pressure=bc_spec.pressure,
            temperature=bc_spec.temperature,
            mass_flow_rate=bc_spec.mass_flow_rate,
            turbulent_intensity=bc_spec.turbulent_intensity,
            turbulent_length_scale=bc_spec.turbulent_length_scale,
        )
        builder.add_boundary(bc)

    # Validate
    issues = builder.validate()

    # Build the case
    try:
        case_path = builder.build(CASES_DIR)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to build case: {str(e)}")

    case_info = {
        "id": case_id,
        "name": spec.name,
        "case_dir": str(case_path),
        "simulation_type": spec.simulation_type,
        "solver": solver_config.solver_name,
        "config": builder.to_dict(),
        "validation_issues": issues,
        "status": "ready",
    }
    _cases[case_id] = case_info
    return case_info


@router.get("/{case_id}")
async def get_case(case_id: str):
    """Get case info by ID."""
    if case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")
    return _cases[case_id]


@router.get("/")
async def list_cases():
    """List all cases."""
    return list(_cases.values())


@router.delete("/{case_id}")
async def delete_case(case_id: str):
    """Delete a case."""
    if case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")

    import shutil
    case_dir = Path(_cases[case_id]["case_dir"])
    if case_dir.exists():
        shutil.rmtree(case_dir)
    del _cases[case_id]
    return {"status": "deleted"}
