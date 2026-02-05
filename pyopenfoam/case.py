"""OpenFOAM case builder - generates complete case directories from configuration."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from pyopenfoam.boundaries import BoundaryCondition, BoundaryType
from pyopenfoam.gpu import GPUConfig
from pyopenfoam.mesh import MeshConfig
from pyopenfoam.solvers import SolverConfig, SolverPreset, TurbulenceModel
from pyopenfoam.stl_utils import STLModel


class SimulationType(str, Enum):
    """High-level simulation types that auto-configure solver presets."""

    EXTERNAL_AERODYNAMICS = "external_aerodynamics"
    INTERNAL_FLOW = "internal_flow"
    HEAT_TRANSFER = "heat_transfer"
    MULTIPHASE = "multiphase"
    COMPRESSIBLE = "compressible"
    CUSTOM = "custom"


@dataclass
class CaseBuilder:
    """Builds a complete OpenFOAM case directory from an STL model and configuration.

    Usage:
        model = STLModel("part.stl")
        builder = CaseBuilder(
            name="my_simulation",
            stl_model=model,
            simulation_type=SimulationType.EXTERNAL_AERODYNAMICS,
        )
        builder.add_boundary(BoundaryCondition(
            patch_name="inlet",
            boundary_type=BoundaryType.INLET_VELOCITY,
            velocity=(10, 0, 0),
        ))
        builder.add_boundary(BoundaryCondition(
            patch_name="outlet",
            boundary_type=BoundaryType.OUTLET_PRESSURE,
            pressure=0,
        ))
        case_path = builder.build("/path/to/cases")
    """

    name: str
    stl_model: Optional[STLModel] = None
    simulation_type: SimulationType = SimulationType.EXTERNAL_AERODYNAMICS
    mesh_config: Optional[MeshConfig] = None
    solver_config: Optional[SolverConfig] = None
    gpu_config: Optional[GPUConfig] = None
    boundaries: list[BoundaryCondition] = field(default_factory=list)

    # Internal state
    _case_dir: Optional[Path] = field(default=None, repr=False)
    _stl_files: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.solver_config is None:
            self.solver_config = self._default_solver_config()
        if self.mesh_config is None:
            self.mesh_config = MeshConfig()
            if self.stl_model:
                if self.simulation_type == SimulationType.INTERNAL_FLOW:
                    self.mesh_config.auto_configure_internal(self.stl_model)
                else:
                    self.mesh_config.auto_configure_from_stl(self.stl_model)
        if self.gpu_config is None:
            self.gpu_config = GPUConfig()

    def _default_solver_config(self) -> SolverConfig:
        """Create default solver config based on simulation type."""
        mapping = {
            SimulationType.EXTERNAL_AERODYNAMICS: SolverPreset.EXTERNAL_AERO,
            SimulationType.INTERNAL_FLOW: SolverPreset.INTERNAL_FLOW,
            SimulationType.HEAT_TRANSFER: SolverPreset.HEAT_TRANSFER,
            SimulationType.MULTIPHASE: SolverPreset.MULTIPHASE_VOF,
            SimulationType.COMPRESSIBLE: SolverPreset.STEADY_COMPRESSIBLE,
            SimulationType.CUSTOM: SolverPreset.STEADY_INCOMPRESSIBLE,
        }
        return SolverConfig(preset=mapping.get(self.simulation_type, SolverPreset.STEADY_INCOMPRESSIBLE))

    def add_boundary(self, bc: BoundaryCondition) -> "CaseBuilder":
        """Add a boundary condition."""
        # Replace existing BC for same patch
        self.boundaries = [b for b in self.boundaries if b.patch_name != bc.patch_name]
        self.boundaries.append(bc)
        return self

    def remove_boundary(self, patch_name: str) -> "CaseBuilder":
        """Remove a boundary condition by patch name."""
        self.boundaries = [b for b in self.boundaries if b.patch_name != patch_name]
        return self

    def set_gpu(self, enabled: bool = True, backend: str = "amgx") -> "CaseBuilder":
        """Enable/disable GPU acceleration."""
        from pyopenfoam.gpu import GPUBackend
        self.gpu_config = GPUConfig(enabled=enabled, backend=GPUBackend(backend))
        return self

    def auto_detect_gpu(self) -> "CaseBuilder":
        """Auto-detect and configure GPU acceleration."""
        self.gpu_config = GPUConfig.auto_detect()
        return self

    def build(self, output_dir: str | Path) -> Path:
        """Generate the complete OpenFOAM case directory.

        Returns the path to the case directory.
        """
        output_dir = Path(output_dir)
        self._case_dir = output_dir / self.name
        if self._case_dir.exists():
            shutil.rmtree(self._case_dir)

        # Create directory structure
        (self._case_dir / "0").mkdir(parents=True)
        (self._case_dir / "constant").mkdir(parents=True)
        (self._case_dir / "system").mkdir(parents=True)

        # Copy and prepare STL files
        self._prepare_stl()

        # Generate system files
        self._write_system_files()

        # Generate constant files
        self._write_constant_files()

        # Generate initial condition files
        self._write_initial_conditions()

        # Generate GPU config if needed
        if self.gpu_config and self.gpu_config.enabled:
            self._write_gpu_config()

        # Generate parallel decomposition if needed
        if self.solver_config.n_processors > 1:
            self._write_decompose_dict()

        # Create .foam file for ParaView
        (self._case_dir / f"{self.name}.foam").touch()

        return self._case_dir

    def _prepare_stl(self):
        """Copy STL files into the case geometry directory."""
        if not self.stl_model:
            return

        geom_dir = self._case_dir / "constant" / "geometry"
        geom_dir.mkdir(parents=True, exist_ok=True)

        # Export regions (or single file)
        exported = self.stl_model.export_multi_region_stl(geom_dir)
        self._stl_files = {name: path.name for name, path in exported.items()}

    def _write_system_files(self):
        """Write all system/ directory files."""
        system_dir = self._case_dir / "system"

        # controlDict
        (system_dir / "controlDict").write_text(
            self.solver_config.generate_control_dict()
        )

        # fvSchemes
        (system_dir / "fvSchemes").write_text(
            self.solver_config.generate_fv_schemes()
        )

        # fvSolution
        (system_dir / "fvSolution").write_text(
            self.solver_config.generate_fv_solution(self.gpu_config)
        )

        # blockMeshDict
        (system_dir / "blockMeshDict").write_text(
            self.mesh_config.generate_block_mesh_dict()
        )

        # snappyHexMeshDict (only if we have STL files)
        if self._stl_files:
            (system_dir / "snappyHexMeshDict").write_text(
                self.mesh_config.generate_snappy_hex_mesh_dict(self._stl_files)
            )
            (system_dir / "surfaceFeatureExtractDict").write_text(
                self.mesh_config.generate_surface_feature_extract_dict(self._stl_files)
            )

    def _write_constant_files(self):
        """Write constant/ directory files."""
        constant_dir = self._case_dir / "constant"

        # transportProperties
        (constant_dir / "transportProperties").write_text(
            self.solver_config.generate_transport_properties()
        )

        # turbulenceProperties
        (constant_dir / "turbulenceProperties").write_text(
            self.solver_config.generate_turbulence_properties()
        )

    def _write_initial_conditions(self):
        """Write 0/ directory field files."""
        zero_dir = self._case_dir / "0"

        # Always write U and p
        fields_to_write = ["U", "p"]

        # Add turbulence fields
        fields_to_write.extend(self.solver_config.turbulence_fields)

        # Add temperature if needed
        if self.solver_config.has_energy:
            fields_to_write.append("T")

        for field_name in fields_to_write:
            content = self._generate_field_file(field_name)
            (zero_dir / field_name).write_text(content)

    def _generate_field_file(self, field_name: str) -> str:
        """Generate an initial condition field file."""
        # Determine field class and dimensions
        field_info = _FIELD_INFO.get(field_name, _FIELD_INFO["_default"])
        field_class = field_info["class"]
        dimensions = field_info["dimensions"]
        internal_field = field_info["internal_field"]

        # Build boundary field
        boundary_entries = []
        for bc in self.boundaries:
            bc_dict = bc.get_field_bc(field_name)
            entry_lines = [f"    {bc.patch_name}", "    {"]
            for key, value in bc_dict.items():
                entry_lines.append(f"        {key}    {value};")
            entry_lines.append("    }")
            boundary_entries.append("\n".join(entry_lines))

        # Add default wall BC for the STL surface if not explicitly set
        stl_patches = set(self._stl_files.keys()) - {"_complete"}
        explicit_patches = {bc.patch_name for bc in self.boundaries}
        for patch in stl_patches:
            if patch not in explicit_patches:
                # Default to wall
                wall_bc = BoundaryCondition(
                    patch_name=patch, boundary_type=BoundaryType.WALL_NO_SLIP
                )
                bc_dict = wall_bc.get_field_bc(field_name)
                entry_lines = [f"    {patch}", "    {"]
                for key, value in bc_dict.items():
                    entry_lines.append(f"        {key}    {value};")
                entry_lines.append("    }")
                boundary_entries.append("\n".join(entry_lines))

        # Add domainBounds default BC (from blockMesh)
        if "domainBounds" not in explicit_patches:
            db_bc = BoundaryCondition(
                patch_name="domainBounds",
                boundary_type=BoundaryType.FREESTREAM,
                velocity=(0, 0, 0),
                pressure=0,
            )
            bc_dict = db_bc.get_field_bc(field_name)
            entry_lines = ["    domainBounds", "    {"]
            for key, value in bc_dict.items():
                entry_lines.append(f"        {key}    {value};")
            entry_lines.append("    }")
            boundary_entries.append("\n".join(entry_lines))

        boundary_block = "\n\n".join(boundary_entries)

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {field_class};
    object      {field_name};
}}

dimensions      {dimensions};

internalField   {internal_field};

boundaryField
{{
{boundary_block}
}}
"""

    def _write_gpu_config(self):
        """Write GPU-specific configuration files."""
        if self.gpu_config.backend.value == "amgx":
            config_path = self._case_dir / "system" / "amgx_config.json"
            config_path.write_text(self.gpu_config.generate_amgx_config())

        env_path = self._case_dir / "setup_gpu.sh"
        env_path.write_text(self.gpu_config.generate_env_setup())
        env_path.chmod(0o755)

    def _write_decompose_dict(self):
        """Write parallel decomposition dictionary."""
        system_dir = self._case_dir / "system"
        (system_dir / "decomposeParDict").write_text(
            self.solver_config.generate_decompose_par_dict()
        )

    def validate(self) -> list[str]:
        """Validate the case configuration and return a list of warnings/errors."""
        issues = []

        if not self.stl_model and not self.boundaries:
            issues.append("WARNING: No STL model and no boundaries defined")

        if not self.boundaries:
            issues.append("WARNING: No boundary conditions defined - defaults will be used")

        # Check for at least one inlet and outlet
        has_inlet = any(
            bc.boundary_type.value.startswith("inlet") for bc in self.boundaries
        )
        has_outlet = any(
            bc.boundary_type.value.startswith("outlet") for bc in self.boundaries
        )
        if not has_inlet:
            issues.append("WARNING: No inlet boundary condition defined")
        if not has_outlet:
            issues.append("WARNING: No outlet boundary condition defined")

        # Check solver-specific requirements
        if self.solver_config.is_transient and self.solver_config.delta_t <= 0:
            issues.append("ERROR: Transient simulation requires positive deltaT")

        if self.solver_config.n_processors > 1 and not self.solver_config.decompose_method:
            issues.append("ERROR: Parallel execution requires a decomposition method")

        return issues

    def to_dict(self) -> dict:
        """Serialize the case configuration for JSON/API."""
        return {
            "name": self.name,
            "simulation_type": self.simulation_type.value,
            "mesh_config": self.mesh_config.to_dict() if self.mesh_config else None,
            "solver_config": self.solver_config.to_dict() if self.solver_config else None,
            "gpu_config": self.gpu_config.to_dict() if self.gpu_config else None,
            "boundaries": [bc.to_dict() for bc in self.boundaries],
            "stl_checksum": self.stl_model.checksum() if self.stl_model else None,
        }

    @classmethod
    def from_dict(cls, data: dict, stl_model: Optional[STLModel] = None) -> "CaseBuilder":
        """Deserialize from dict."""
        boundaries = [
            BoundaryCondition.from_dict(bc) for bc in data.get("boundaries", [])
        ]
        solver_config = None
        if data.get("solver_config"):
            sc = data["solver_config"]
            solver_config = SolverConfig(
                preset=SolverPreset(sc["preset"]),
                turbulence_model=TurbulenceModel(sc.get("turbulence_model", "kOmegaSST")),
                kinematic_viscosity=sc.get("kinematic_viscosity", 1.5e-5),
                density=sc.get("density", 1.225),
                end_time=sc.get("end_time", 1000),
                delta_t=sc.get("delta_t", 1),
                write_interval=sc.get("write_interval", 100),
                n_processors=sc.get("n_processors", 1),
            )
        return cls(
            name=data["name"],
            stl_model=stl_model,
            simulation_type=SimulationType(data.get("simulation_type", "external_aerodynamics")),
            solver_config=solver_config,
            boundaries=boundaries,
        )


# Field metadata for initial condition generation
_FIELD_INFO = {
    "U": {
        "class": "volVectorField",
        "dimensions": "[0 1 -1 0 0 0 0]",
        "internal_field": "uniform (0 0 0)",
    },
    "p": {
        "class": "volScalarField",
        "dimensions": "[0 2 -2 0 0 0 0]",
        "internal_field": "uniform 0",
    },
    "T": {
        "class": "volScalarField",
        "dimensions": "[0 0 0 1 0 0 0]",
        "internal_field": "uniform 300",
    },
    "k": {
        "class": "volScalarField",
        "dimensions": "[0 2 -2 0 0 0 0]",
        "internal_field": "uniform 0.1",
    },
    "omega": {
        "class": "volScalarField",
        "dimensions": "[0 0 -1 0 0 0 0]",
        "internal_field": "uniform 100",
    },
    "epsilon": {
        "class": "volScalarField",
        "dimensions": "[0 2 -3 0 0 0 0]",
        "internal_field": "uniform 10",
    },
    "nut": {
        "class": "volScalarField",
        "dimensions": "[0 2 -1 0 0 0 0]",
        "internal_field": "uniform 0",
    },
    "nuTilda": {
        "class": "volScalarField",
        "dimensions": "[0 2 -1 0 0 0 0]",
        "internal_field": "uniform 0",
    },
    "_default": {
        "class": "volScalarField",
        "dimensions": "[0 0 0 0 0 0 0]",
        "internal_field": "uniform 0",
    },
}
