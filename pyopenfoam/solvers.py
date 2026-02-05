"""Solver configuration and presets for OpenFOAM simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TurbulenceModel(str, Enum):
    LAMINAR = "laminar"
    K_EPSILON = "kEpsilon"
    K_OMEGA_SST = "kOmegaSST"
    SPALART_ALLMARAS = "SpalartAllmaras"
    REALIZABLE_K_EPSILON = "realizableKE"
    K_OMEGA = "kOmega"
    LES_SMAGORINSKY = "Smagorinsky"
    LES_DYNAMIC_K = "dynamicKEqn"


class SolverPreset(str, Enum):
    """Pre-configured solver setups for common simulation types."""

    STEADY_INCOMPRESSIBLE = "steady_incompressible"       # simpleFoam
    TRANSIENT_INCOMPRESSIBLE = "transient_incompressible"  # pisoFoam / pimpleFoam
    STEADY_COMPRESSIBLE = "steady_compressible"            # rhoSimpleFoam
    TRANSIENT_COMPRESSIBLE = "transient_compressible"      # rhoPimpleFoam
    HEAT_TRANSFER = "heat_transfer"                        # buoyantSimpleFoam
    MULTIPHASE_VOF = "multiphase_vof"                      # interFoam
    EXTERNAL_AERO = "external_aero"                        # simpleFoam with high-Re settings
    INTERNAL_FLOW = "internal_flow"                        # simpleFoam / pimpleFoam
    CONJUGATE_HEAT = "conjugate_heat"                      # chtMultiRegionFoam
    POTENTIAL_FLOW = "potential_flow"                       # potentialFoam


@dataclass
class SolverConfig:
    """Complete solver configuration for an OpenFOAM case.

    Configure the solver, turbulence model, fluid properties, numerical schemes,
    and run controls.
    """

    preset: SolverPreset = SolverPreset.STEADY_INCOMPRESSIBLE
    turbulence_model: TurbulenceModel = TurbulenceModel.K_OMEGA_SST

    # Fluid properties
    kinematic_viscosity: float = 1.5e-5   # nu (m^2/s) - air at 20C
    density: float = 1.225                # rho (kg/m^3) - air at 20C
    dynamic_viscosity: Optional[float] = None  # mu (Pa.s) - computed from nu*rho if None

    # Thermal properties (for heat transfer)
    specific_heat: float = 1005.0   # Cp (J/kg/K)
    prandtl_number: float = 0.71
    thermal_conductivity: Optional[float] = None

    # Run controls
    end_time: float = 1000
    delta_t: float = 1
    write_interval: float = 100
    max_courant: float = 1.0
    adjustable_time_step: bool = False

    # Numerical controls
    n_correctors: int = 2
    n_non_orthogonal_correctors: int = 1
    n_outer_correctors: int = 1  # For PIMPLE

    # Relaxation factors
    p_relaxation: float = 0.3
    u_relaxation: float = 0.7
    turbulence_relaxation: float = 0.7

    # Convergence
    p_tolerance: float = 1e-6
    u_tolerance: float = 1e-5
    residual_control: Optional[dict] = None

    # Parallel
    n_processors: int = 1
    decompose_method: str = "scotch"

    @property
    def solver_name(self) -> str:
        """Return the OpenFOAM solver application name."""
        mapping = {
            SolverPreset.STEADY_INCOMPRESSIBLE: "simpleFoam",
            SolverPreset.TRANSIENT_INCOMPRESSIBLE: "pimpleFoam",
            SolverPreset.STEADY_COMPRESSIBLE: "rhoSimpleFoam",
            SolverPreset.TRANSIENT_COMPRESSIBLE: "rhoPimpleFoam",
            SolverPreset.HEAT_TRANSFER: "buoyantSimpleFoam",
            SolverPreset.MULTIPHASE_VOF: "interFoam",
            SolverPreset.EXTERNAL_AERO: "simpleFoam",
            SolverPreset.INTERNAL_FLOW: "simpleFoam",
            SolverPreset.CONJUGATE_HEAT: "chtMultiRegionFoam",
            SolverPreset.POTENTIAL_FLOW: "potentialFoam",
        }
        return mapping[self.preset]

    @property
    def is_transient(self) -> bool:
        return self.preset in (
            SolverPreset.TRANSIENT_INCOMPRESSIBLE,
            SolverPreset.TRANSIENT_COMPRESSIBLE,
            SolverPreset.MULTIPHASE_VOF,
        )

    @property
    def is_compressible(self) -> bool:
        return self.preset in (
            SolverPreset.STEADY_COMPRESSIBLE,
            SolverPreset.TRANSIENT_COMPRESSIBLE,
            SolverPreset.CONJUGATE_HEAT,
        )

    @property
    def has_energy(self) -> bool:
        return self.preset in (
            SolverPreset.HEAT_TRANSFER,
            SolverPreset.STEADY_COMPRESSIBLE,
            SolverPreset.TRANSIENT_COMPRESSIBLE,
            SolverPreset.CONJUGATE_HEAT,
        )

    @property
    def turbulence_fields(self) -> list[str]:
        """Return the field names required by the selected turbulence model."""
        model = self.turbulence_model
        if model == TurbulenceModel.LAMINAR:
            return []
        if model in (TurbulenceModel.K_EPSILON, TurbulenceModel.REALIZABLE_K_EPSILON):
            return ["k", "epsilon", "nut"]
        if model in (TurbulenceModel.K_OMEGA_SST, TurbulenceModel.K_OMEGA):
            return ["k", "omega", "nut"]
        if model == TurbulenceModel.SPALART_ALLMARAS:
            return ["nuTilda", "nut"]
        if model in (TurbulenceModel.LES_SMAGORINSKY, TurbulenceModel.LES_DYNAMIC_K):
            return ["k", "nut"]
        return ["k", "omega", "nut"]

    def generate_control_dict(self) -> str:
        """Generate controlDict content."""
        time_scheme = "adjustableRunTime" if self.adjustable_time_step else "timeStep"
        write_format = "ascii"

        functions = ""
        # Add force coefficients function object for external aero
        if self.preset == SolverPreset.EXTERNAL_AERO:
            functions = """
functions
{
    forceCoeffs
    {
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             yes;
        patches         (walls);
        rho             rhoInf;
        rhoInf          """ + str(self.density) + """;
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        CofR            (0 0 0);
        pitchAxis       (0 0 1);
        magUInf         1;
        lRef            1;
        Aref            1;
    }
}"""

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}

application     {self.solver_name};

startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {self.end_time};

deltaT          {self.delta_t};

writeControl    {time_scheme};
writeInterval   {self.write_interval};

purgeWrite      0;
writeFormat     {write_format};
writePrecision  8;
writeCompression off;

timeFormat      general;
timePrecision   6;

runTimeModifiable true;
{functions}
"""

    def generate_fv_schemes(self) -> str:
        """Generate fvSchemes content based on solver preset."""
        if self.is_transient:
            ddt_scheme = "Euler"
        else:
            ddt_scheme = "steadyState"

        if self.preset == SolverPreset.EXTERNAL_AERO:
            div_u = "bounded Gauss linearUpwindV grad(U)"
            div_turb = "bounded Gauss linearUpwind default"
        else:
            div_u = "bounded Gauss linearUpwindV grad(U)"
            div_turb = "bounded Gauss upwind"

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}}

ddtSchemes
{{
    default         {ddt_scheme};
}}

gradSchemes
{{
    default         Gauss linear;
    grad(p)         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
}}

divSchemes
{{
    default         none;
    div(phi,U)      {div_u};
    div(phi,k)      {div_turb};
    div(phi,omega)  {div_turb};
    div(phi,epsilon) {div_turb};
    div(phi,nuTilda) {div_turb};
    div(phi,T)      {div_turb};
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}

laplacianSchemes
{{
    default         Gauss linear corrected;
}}

interpolationSchemes
{{
    default         linear;
}}

snGradSchemes
{{
    default         corrected;
}}

wallDist
{{
    method          meshWave;
}}
"""

    def generate_fv_solution(self, gpu_config=None) -> str:
        """Generate fvSolution content."""
        # GPU solver overrides
        p_solver = self._pressure_solver_block(gpu_config)
        u_solver = self._velocity_solver_block(gpu_config)

        # Algorithm selection
        if self.preset in (SolverPreset.STEADY_INCOMPRESSIBLE,
                           SolverPreset.EXTERNAL_AERO,
                           SolverPreset.INTERNAL_FLOW):
            algorithm = "SIMPLE"
            algorithm_block = f"""SIMPLE
{{
    nNonOrthogonalCorrectors {self.n_non_orthogonal_correctors};
    consistent      yes;

    residualControl
    {{
        p               {self.p_tolerance};
        U               {self.u_tolerance};
        "(k|omega|epsilon|nuTilda)" 1e-4;
    }}
}}"""
        elif self.is_transient:
            algorithm = "PIMPLE"
            algorithm_block = f"""PIMPLE
{{
    nNonOrthogonalCorrectors {self.n_non_orthogonal_correctors};
    nCorrectors     {self.n_correctors};
    nOuterCorrectors {self.n_outer_correctors};
}}"""
        else:
            algorithm = "SIMPLE"
            algorithm_block = f"""SIMPLE
{{
    nNonOrthogonalCorrectors {self.n_non_orthogonal_correctors};
    consistent      yes;
}}"""

        # Load GPU libraries if needed
        libs_block = ""
        if gpu_config and gpu_config.enabled:
            libs = gpu_config.get_required_libs()
            if libs:
                lib_entries = " ".join(f'"{lib}"' for lib in libs)
                libs_block = f"\nlibs ({lib_entries});\n"

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}}
{libs_block}
solvers
{{
{p_solver}

{u_solver}

    "(k|omega|epsilon|nuTilda)"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.1;
    }}

    "(k|omega|epsilon|nuTilda)Final"
    {{
        $"(k|omega|epsilon|nuTilda)";
        relTol          0;
    }}
}}

{algorithm_block}

relaxationFactors
{{
    fields
    {{
        p               {self.p_relaxation};
    }}
    equations
    {{
        U               {self.u_relaxation};
        "(k|omega|epsilon|nuTilda)" {self.turbulence_relaxation};
    }}
}}
"""

    def _pressure_solver_block(self, gpu_config=None) -> str:
        if gpu_config and gpu_config.enabled:
            return gpu_config.get_pressure_solver_block()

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

    def _velocity_solver_block(self, gpu_config=None) -> str:
        return """    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-6;
        relTol          0.1;
    }

    UFinal
    {
        $U;
        relTol          0;
    }"""

    def generate_transport_properties(self) -> str:
        """Generate transportProperties file."""
        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}

transportModel  Newtonian;

nu              [0 2 -1 0 0 0 0] {self.kinematic_viscosity};
"""

    def generate_turbulence_properties(self) -> str:
        """Generate turbulenceProperties file."""
        model = self.turbulence_model

        if model == TurbulenceModel.LAMINAR:
            return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}}

simulationType  laminar;
"""

        if model in (TurbulenceModel.LES_SMAGORINSKY, TurbulenceModel.LES_DYNAMIC_K):
            return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}}

simulationType  LES;

LES
{{
    LESModel        {model.value};
    turbulence      on;
    printCoeffs     on;
    delta           cubeRootVol;
}}
"""

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}}

simulationType  RAS;

RAS
{{
    RASModel        {model.value};
    turbulence      on;
    printCoeffs     on;
}}
"""

    def generate_decompose_par_dict(self) -> str:
        """Generate decomposeParDict for parallel execution."""
        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}

numberOfSubdomains {self.n_processors};

method          {self.decompose_method};
"""

    def to_dict(self) -> dict:
        """Serialize for JSON/API."""
        return {
            "preset": self.preset.value,
            "solver_name": self.solver_name,
            "turbulence_model": self.turbulence_model.value,
            "kinematic_viscosity": self.kinematic_viscosity,
            "density": self.density,
            "end_time": self.end_time,
            "delta_t": self.delta_t,
            "write_interval": self.write_interval,
            "n_processors": self.n_processors,
            "is_transient": self.is_transient,
        }
