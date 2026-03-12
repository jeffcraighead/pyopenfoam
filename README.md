# PyOpenFOAM

Cross-platform OpenFOAM simulation tools with GPU acceleration, 3D visualization, and automated design optimization. Supports Linux, WSL, and macOS (including Apple Silicon).

## Features

- **STL Model Import** - Upload 3D models, auto-detect boundaries and openings, repair geometry
- **Visual Configuration** - Three.js-based 3D viewer for specifying boundaries, inlets/outlets, and simulation parameters
- **Case Generation** - Automatically generates valid OpenFOAM case directories (blockMesh, snappyHexMesh, solver configs)
- **GPU/CPU Acceleration** - NVIDIA AmgX, PETSc (CUDA/HIP), Ginkgo on Linux; Apple Accelerate on macOS
- **Simulation Execution** - Run and monitor simulations with real-time residual tracking
- **Post-Processing** - Extract metrics, generate plots, export VTK for ParaView
- **Design Optimization** - Automated parameter sweeps with grid, random, Latin Hypercube, and Bayesian methods
- **Web Interface** - Browser-based UI for interactive simulation setup and monitoring
- **CLI Tools** - Command-line interface for scripting and automation
- **Python API** - Programmatic access for custom workflows and integration

## Quick Start

### Installation

```bash
pip install -e .
```

### Web Interface

```bash
pyopenfoam server
# Open http://localhost:8000
```

### CLI Usage

```bash
# Run a simulation from an STL file
pyopenfoam run model.stl --type external_aerodynamics --velocity 10 0 0 --gpu

# Build case only (no execution)
pyopenfoam run model.stl --build-only --output ./my_case

# Analyze results
pyopenfoam analyze ./cases/my_simulation --metrics --plot

# Run a parameter sweep
pyopenfoam sweep model.stl sweep_config.json --trials 50 --method bayesian

# Check GPU support
pyopenfoam gpu-check

# Show STL model info
pyopenfoam info model.stl --regions
```

### Python API

```python
from pyopenfoam import (
    CaseBuilder, SimulationType,
    BoundaryCondition, BoundaryType,
    STLModel, SimulationRunner, ResultsProcessor,
)

# Load model
model = STLModel("part.stl")
model.repair()

# Configure simulation
builder = CaseBuilder(
    name="my_sim",
    stl_model=model,
    simulation_type=SimulationType.EXTERNAL_AERODYNAMICS,
)

# Set boundaries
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

# Enable GPU
builder.auto_detect_gpu()

# Build and run
case_path = builder.build("./cases")
runner = SimulationRunner(case_path)
runner.run_full()

# Analyze
processor = ResultsProcessor(case_path)
metrics = processor.extract_metrics()
print(metrics)
```

### Automated Design Optimization

```python
from pyopenfoam import DesignOptimizer, ParameterSpace

params = ParameterSpace()
params.add("inlet_velocity", min_value=5, max_value=50)
params.add("mesh_refinement", min_value=2, max_value=5, step=1)

optimizer = DesignOptimizer(
    base_case=builder,
    parameter_space=params,
    objective_fn=lambda m: m.get("cd_mean", float("inf")),
    output_dir="./optimization",
)

results = optimizer.run_study(n_trials=30, method="bayesian")
best = optimizer.best_result
optimizer.export_results(format="csv")
optimizer.generate_report()
```

## Supported Simulation Types

| Type | Solver | Use Case |
|------|--------|----------|
| External Aerodynamics | simpleFoam | Drag/lift analysis, vehicle aero |
| Internal Flow | simpleFoam/pimpleFoam | Pipe flow, HVAC, manifolds |
| Heat Transfer | buoyantSimpleFoam | Cooling, natural convection |
| Multiphase | interFoam | Free surface, liquid-gas |
| Compressible | rhoSimpleFoam | High-speed flow, shock waves |

## Acceleration

Acceleration targets the pressure equation solve, which typically dominates runtime (60-70% of wall time).

### Linux/WSL - GPU Backends

| Backend | GPU | Library |
|---------|-----|---------|
| AmgX | NVIDIA | libamgx4Foam |
| PETSc (CUDA) | NVIDIA | libpetsc4Foam |
| PETSc (HIP) | AMD | libpetsc4Foam |
| Ginkgo | NVIDIA/AMD/Intel | libOGL |

Expected speedups: 2-7x depending on mesh size and solver configuration.

### macOS - Apple Accelerate

On macOS (including Apple Silicon), PyOpenFOAM uses the Apple Accelerate framework (vecLib) which provides CPU-optimized BLAS, LAPACK, and sparse solver routines. This is automatically detected and configured.

- Uses performance cores only on Apple Silicon (P-cores, not E-cores)
- Sets `VECLIB_MAXIMUM_THREADS` and `OMP_NUM_THREADS` for optimal throughput
- No additional library installation required

```bash
# Check acceleration availability
pyopenfoam gpu-check
```

## Platform Support

| Platform | OpenFOAM Install | Acceleration |
|----------|-----------------|--------------|
| Ubuntu/Debian | apt (openfoam12) | NVIDIA AmgX, PETSc, Ginkgo |
| WSL | apt (openfoam12) | NVIDIA AmgX, PETSc, Ginkgo |
| macOS (Homebrew) | `brew install gerlero/openfoam/openfoam` | Apple Accelerate |
| macOS (source) | ~/OpenFOAM/OpenFOAM-* | Apple Accelerate |
| Docker | Included | GPU passthrough (Linux) |

### macOS Installation

```bash
# Install OpenFOAM via Homebrew
brew install --no-quarantine gerlero/openfoam/openfoam

# Or a specific version
brew install --no-quarantine gerlero/openfoam/openfoam@2506

# Install PyOpenFOAM
pip install -e .

# Verify
pyopenfoam gpu-check
```

## Architecture

```
pyopenfoam/
├── pyopenfoam/              # Core Python package
│   ├── stl_utils.py         # STL loading, analysis, region detection
│   ├── case.py              # OpenFOAM case builder
│   ├── mesh.py              # Mesh generation (blockMesh, snappyHexMesh)
│   ├── boundaries.py        # Boundary condition definitions
│   ├── solvers.py           # Solver configuration and presets
│   ├── gpu.py               # Acceleration (AmgX, PETSc, Ginkgo, Accelerate)
│   ├── platform.py          # Cross-platform detection (OS, arch, OpenFOAM install)
│   ├── runner.py            # Simulation execution and monitoring
│   ├── postprocess.py       # Results processing and visualization
│   └── optimization.py      # Parameter sweeps and design optimization
├── server/                  # FastAPI web server
│   ├── app.py               # Main application
│   ├── api/                 # REST API endpoints
│   │   ├── models.py        # STL upload and management
│   │   ├── cases.py         # Case configuration
│   │   ├── simulations.py   # Simulation control
│   │   └── results.py       # Results and export
│   └── static/              # Web UI (Three.js)
├── cli/                     # Command-line interface
│   └── main.py
├── examples/                # Example scripts
│   ├── basic_simulation.py
│   ├── parameter_sweep.py
│   └── sweep_config.json
├── Dockerfile              # Linux x86_64 container
├── Dockerfile.macos        # ARM64 container (for macOS Docker Desktop)
├── setup.py
└── requirements.txt
```

## REST API

The web server exposes a full REST API at `http://localhost:8000/docs`:

- `POST /api/models/upload` - Upload STL file
- `GET /api/models/{id}/geometry` - Get model geometry for viewer
- `POST /api/cases/create` - Create simulation case
- `POST /api/simulations/run` - Start simulation
- `GET /api/simulations/{id}` - Get simulation status
- `GET /api/results/{id}/metrics` - Get simulation metrics
- `GET /api/results/{id}/export` - Download results
- `WS /ws/simulation/{id}` - Real-time progress via WebSocket

## Requirements

- Python 3.10+
- OpenFOAM 10+ (12 recommended)
- **Linux GPU**: NVIDIA GPU with CUDA drivers and amgx4Foam/petsc4Foam compiled
- **macOS**: Homebrew OpenFOAM (`gerlero/openfoam/openfoam`)

## Docker

```bash
# Linux x86_64
docker build -t pyopenfoam .
docker run -p 8000:8000 pyopenfoam

# ARM64 (Apple Silicon via Docker Desktop)
docker build --platform linux/arm64 -f Dockerfile.macos -t pyopenfoam-arm .
docker run -p 8000:8000 pyopenfoam-arm
```

## OpenFOAM Case Structure

Every generated case follows the standard OpenFOAM layout:

```
case_name/
├── 0/                    # Initial & boundary conditions
│   ├── U                 # Velocity field
│   ├── p                 # Pressure field
│   ├── k                 # Turbulent kinetic energy
│   ├── omega             # Specific dissipation rate
│   └── nut               # Turbulent viscosity
├── constant/
│   ├── geometry/         # STL files
│   ├── transportProperties
│   └── turbulenceProperties
├── system/
│   ├── controlDict
│   ├── fvSchemes
│   ├── fvSolution
│   ├── blockMeshDict
│   ├── snappyHexMeshDict
│   └── surfaceFeatureExtractDict
└── case_name.foam        # ParaView loader
```
