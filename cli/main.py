"""Command-line interface for PyOpenFOAM.

Usage:
    pyopenfoam server                          Start the web server
    pyopenfoam run <stl> [options]              Run a simulation
    pyopenfoam sweep <stl> <config>             Run a parameter sweep
    pyopenfoam analyze <case_dir>               Analyze completed results
    pyopenfoam info <stl>                       Show STL model info
    pyopenfoam gpu-check                        Check GPU availability
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="pyopenfoam",
        description="PyOpenFOAM - GPU-Accelerated OpenFOAM Simulation Tools",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Server command
    server_parser = subparsers.add_parser("server", help="Start the web server")
    server_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    server_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    server_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run a simulation from an STL file")
    run_parser.add_argument("stl", help="Path to STL file")
    run_parser.add_argument("--name", default="simulation", help="Case name")
    run_parser.add_argument("--type", dest="sim_type", default="external_aerodynamics",
                           choices=["external_aerodynamics", "internal_flow", "heat_transfer",
                                   "multiphase", "compressible"],
                           help="Simulation type")
    run_parser.add_argument("--output", "-o", default="./cases", help="Output directory")
    run_parser.add_argument("--velocity", type=float, nargs=3, default=[10, 0, 0],
                           metavar=("VX", "VY", "VZ"), help="Inlet velocity (m/s)")
    run_parser.add_argument("--pressure", type=float, default=0, help="Outlet pressure (Pa)")
    run_parser.add_argument("--viscosity", type=float, default=1.5e-5, help="Kinematic viscosity (m²/s)")
    run_parser.add_argument("--density", type=float, default=1.225, help="Density (kg/m³)")
    run_parser.add_argument("--turbulence", default="kOmegaSST",
                           choices=["kOmegaSST", "kEpsilon", "SpalartAllmaras", "laminar"],
                           help="Turbulence model")
    run_parser.add_argument("--end-time", type=float, default=1000, help="End time / iterations")
    run_parser.add_argument("--write-interval", type=float, default=100, help="Write interval")
    run_parser.add_argument("--refinement", type=int, default=3, help="Surface refinement level")
    run_parser.add_argument("--layers", type=int, default=3, help="Boundary layer count")
    run_parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration")
    run_parser.add_argument("--gpu-backend", default="amgx",
                           choices=["amgx", "petsc_cuda", "petsc_hip", "ginkgo", "accelerate"],
                           help="GPU/acceleration backend")
    run_parser.add_argument("--procs", type=int, default=1, help="Number of processors")
    run_parser.add_argument("--mesh-only", action="store_true", help="Only generate mesh")
    run_parser.add_argument("--build-only", action="store_true", help="Only build case (no execution)")
    run_parser.add_argument("--vtk", action="store_true", help="Convert results to VTK")
    run_parser.add_argument("--plot", action="store_true", help="Generate residual plot")

    # Sweep command
    sweep_parser = subparsers.add_parser("sweep", help="Run a parameter sweep")
    sweep_parser.add_argument("stl", help="Path to STL file")
    sweep_parser.add_argument("config", help="Path to sweep configuration JSON")
    sweep_parser.add_argument("--output", "-o", default="./sweep_results", help="Output directory")
    sweep_parser.add_argument("--method", default="latin_hypercube",
                             choices=["grid", "random", "latin_hypercube", "bayesian"],
                             help="Sampling method")
    sweep_parser.add_argument("--trials", type=int, default=20, help="Number of trials")
    sweep_parser.add_argument("--parallel", type=int, default=1, help="Parallel simulations")
    sweep_parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze simulation results")
    analyze_parser.add_argument("case_dir", help="Path to OpenFOAM case directory")
    analyze_parser.add_argument("--metrics", action="store_true", help="Print extracted metrics")
    analyze_parser.add_argument("--residuals", action="store_true", help="Print residual summary")
    analyze_parser.add_argument("--plot", action="store_true", help="Generate residual plot")
    analyze_parser.add_argument("--vtk", action="store_true", help="Convert to VTK")
    analyze_parser.add_argument("--field-plot", type=str, help="Generate field slice plot")
    analyze_parser.add_argument("--export-json", type=str, help="Export metrics to JSON file")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show STL model information")
    info_parser.add_argument("stl", help="Path to STL file")
    info_parser.add_argument("--regions", action="store_true", help="Detect and show regions")
    info_parser.add_argument("--repair", action="store_true", help="Repair and show changes")

    # GPU check command
    subparsers.add_parser("gpu-check", help="Check GPU availability and OpenFOAM GPU support")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    commands = {
        "server": cmd_server,
        "run": cmd_run,
        "sweep": cmd_sweep,
        "analyze": cmd_analyze,
        "info": cmd_info,
        "gpu-check": cmd_gpu_check,
    }
    commands[args.command](args)


def cmd_server(args):
    """Start the web server."""
    from server.app import start_server
    print(f"Starting PyOpenFOAM server on {args.host}:{args.port}")
    start_server(host=args.host, port=args.port, reload=args.reload)


def cmd_run(args):
    """Run a simulation."""
    from pyopenfoam.stl_utils import STLModel
    from pyopenfoam.case import CaseBuilder, SimulationType
    from pyopenfoam.boundaries import BoundaryCondition, BoundaryType
    from pyopenfoam.solvers import SolverConfig, SolverPreset, TurbulenceModel
    from pyopenfoam.gpu import GPUConfig, GPUBackend
    from pyopenfoam.mesh import MeshConfig
    from pyopenfoam.runner import SimulationRunner
    from pyopenfoam.postprocess import ResultsProcessor

    # Load and analyze STL
    print(f"Loading STL: {args.stl}")
    model = STLModel(args.stl)
    model.repair()
    a = model.analysis
    print(f"  Faces: {a.num_faces}, Vertices: {a.num_vertices}")
    print(f"  Watertight: {a.is_watertight}")
    print(f"  Bounding box: {a.bounding_box_size}")

    # Map simulation type
    sim_type_map = {
        "external_aerodynamics": SimulationType.EXTERNAL_AERODYNAMICS,
        "internal_flow": SimulationType.INTERNAL_FLOW,
        "heat_transfer": SimulationType.HEAT_TRANSFER,
        "multiphase": SimulationType.MULTIPHASE,
        "compressible": SimulationType.COMPRESSIBLE,
    }

    # Solver preset mapping
    preset_map = {
        "external_aerodynamics": SolverPreset.EXTERNAL_AERO,
        "internal_flow": SolverPreset.INTERNAL_FLOW,
        "heat_transfer": SolverPreset.HEAT_TRANSFER,
        "multiphase": SolverPreset.MULTIPHASE_VOF,
        "compressible": SolverPreset.STEADY_COMPRESSIBLE,
    }

    solver_config = SolverConfig(
        preset=preset_map[args.sim_type],
        turbulence_model=TurbulenceModel(args.turbulence),
        kinematic_viscosity=args.viscosity,
        density=args.density,
        end_time=args.end_time,
        write_interval=args.write_interval,
        n_processors=args.procs,
    )

    mesh_config = MeshConfig(
        surface_refinement_min=max(1, args.refinement - 1),
        surface_refinement_max=args.refinement,
        n_surface_layers=args.layers,
    )
    if args.sim_type == "internal_flow":
        mesh_config.auto_configure_internal(model)
    else:
        mesh_config.auto_configure_from_stl(model)

    gpu_config = GPUConfig()
    if args.gpu:
        gpu_config = GPUConfig(enabled=True, backend=GPUBackend(args.gpu_backend))
        print(f"  GPU: {args.gpu_backend}")

    # Build case
    builder = CaseBuilder(
        name=args.name,
        stl_model=model,
        simulation_type=sim_type_map[args.sim_type],
        mesh_config=mesh_config,
        solver_config=solver_config,
        gpu_config=gpu_config,
    )

    # Add default boundaries
    builder.add_boundary(BoundaryCondition(
        patch_name="inlet",
        boundary_type=BoundaryType.INLET_VELOCITY,
        velocity=tuple(args.velocity),
    ))
    builder.add_boundary(BoundaryCondition(
        patch_name="outlet",
        boundary_type=BoundaryType.OUTLET_PRESSURE,
        pressure=args.pressure,
    ))

    # Validate
    issues = builder.validate()
    for issue in issues:
        print(f"  {issue}")

    # Build
    print(f"\nBuilding case in {args.output}/{args.name}")
    case_path = builder.build(args.output)
    print(f"  Case directory: {case_path}")

    if args.build_only:
        print("Build-only mode: case files generated, not executing")
        return

    # Run
    def log_fn(msg):
        print(f"  {msg}")

    def progress_fn(p):
        if p.progress_fraction > 0:
            pct = p.progress_fraction * 100
            print(f"  [{p.status.value}] {pct:.1f}% - Time: {p.current_time}/{p.end_time}")

    runner = SimulationRunner(case_path, log_callback=log_fn, progress_callback=progress_fn)

    if args.mesh_only:
        print("\nGenerating mesh...")
        runner.run_meshing()
        print("Mesh generation complete")
        return

    print("\nRunning simulation...")
    progress = runner.run_full()
    print(f"\nSimulation {progress.status.value}")
    print(f"  Wall time: {progress.wall_time_seconds:.1f}s")
    if progress.mesh_cells:
        print(f"  Mesh cells: {progress.mesh_cells:,}")

    # Post-processing
    if args.vtk:
        print("\nConverting to VTK...")
        vtk_dir = runner.convert_to_vtk()
        print(f"  VTK files: {vtk_dir}")

    if args.plot:
        processor = ResultsProcessor(case_path)
        plot = processor.generate_residual_plot()
        if plot:
            print(f"  Residual plot: {plot}")

    # Print metrics
    processor = ResultsProcessor(case_path)
    metrics = processor.extract_metrics()
    print("\nKey Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6g}")
        else:
            print(f"  {k}: {v}")


def cmd_sweep(args):
    """Run a parameter sweep."""
    from pyopenfoam.stl_utils import STLModel
    from pyopenfoam.case import CaseBuilder, SimulationType
    from pyopenfoam.boundaries import BoundaryCondition, BoundaryType
    from pyopenfoam.solvers import SolverConfig, SolverPreset
    from pyopenfoam.optimization import DesignOptimizer, ParameterSpace, Parameter

    # Load config
    config = json.loads(Path(args.config).read_text())

    # Load STL
    model = STLModel(args.stl)
    model.repair()

    # Build parameter space
    param_space = ParameterSpace()
    for p in config.get("parameters", []):
        param_space.add(
            name=p["name"],
            min_value=p["min"],
            max_value=p["max"],
            step=p.get("step"),
            log_scale=p.get("log_scale", False),
            description=p.get("description", ""),
        )

    # Build base case
    base_case = CaseBuilder(
        name="sweep",
        stl_model=model,
        simulation_type=SimulationType(config.get("simulation_type", "external_aerodynamics")),
    )

    # Add boundaries from config
    for bc_spec in config.get("boundaries", []):
        base_case.add_boundary(BoundaryCondition(
            patch_name=bc_spec["patch_name"],
            boundary_type=BoundaryType(bc_spec["boundary_type"]),
            velocity=tuple(bc_spec["velocity"]) if "velocity" in bc_spec else None,
            pressure=bc_spec.get("pressure"),
        ))

    # Objective function
    objective_field = config.get("objective", "cd_mean")
    def objective_fn(metrics):
        return metrics.get(objective_field, float("inf"))

    minimize = config.get("minimize", True)

    # Run optimization
    optimizer = DesignOptimizer(
        base_case=base_case,
        parameter_space=param_space,
        objective_fn=objective_fn,
        output_dir=args.output,
        minimize=minimize,
    )

    print(f"Running parameter sweep: {args.trials} trials with method={args.method}")
    results = optimizer.run_study(
        n_trials=args.trials,
        method=args.method,
        seed=args.seed,
        n_parallel=args.parallel,
    )

    # Export results
    csv_path = optimizer.export_results(format="csv")
    json_path = optimizer.export_results(format="json")
    report_path = optimizer.generate_report()

    print(f"\nCompleted {len(results)} simulations")
    print(f"  Successful: {sum(1 for r in results if r.success)}")
    best = optimizer.best_result
    if best:
        print(f"  Best objective ({objective_field}): {objective_fn(best.metrics):.6g}")
        print(f"  Best parameters: {json.dumps(best.parameters, indent=2)}")
    print(f"\nResults exported:")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")
    print(f"  Report: {report_path}")


def cmd_analyze(args):
    """Analyze simulation results."""
    from pyopenfoam.postprocess import ResultsProcessor
    from pyopenfoam.runner import SimulationRunner

    processor = ResultsProcessor(args.case_dir)

    print(f"Case: {args.case_dir}")
    print(f"Time steps: {len(processor.time_steps)}")
    print(f"Latest time: {processor.latest_time}")
    print(f"Available fields: {', '.join(processor.available_fields)}")

    if args.metrics:
        print("\nMetrics:")
        metrics = processor.extract_metrics()
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6g}")
            else:
                print(f"  {k}: {v}")

    if args.residuals:
        print("\nResidual Summary:")
        residuals = processor.read_residuals_from_log()
        for field, values in residuals.items():
            if values:
                print(f"  {field}: initial={values[0]:.2e}, final={values[-1]:.2e}, iterations={len(values)}")

    if args.plot:
        plot = processor.generate_residual_plot()
        if plot:
            print(f"\nResidual plot: {plot}")

    if args.vtk:
        runner = SimulationRunner(args.case_dir)
        vtk_dir = runner.convert_to_vtk()
        print(f"\nVTK files: {vtk_dir}")

    if args.field_plot:
        plot = processor.generate_field_plot(args.field_plot)
        if plot:
            print(f"\nField plot: {plot}")

    if args.export_json:
        metrics = processor.extract_metrics()
        Path(args.export_json).write_text(json.dumps(metrics, indent=2, default=str))
        print(f"\nMetrics exported: {args.export_json}")


def cmd_info(args):
    """Show STL model information."""
    from pyopenfoam.stl_utils import STLModel

    model = STLModel(args.stl)
    if args.repair:
        model.repair()
        print("Model repaired")

    a = model.analysis
    print(f"File: {args.stl}")
    print(f"Faces: {a.num_faces:,}")
    print(f"Vertices: {a.num_vertices:,}")
    print(f"Watertight: {a.is_watertight}")
    if a.volume:
        print(f"Volume: {a.volume:.6g} m³")
    print(f"Surface Area: {a.surface_area:.6g} m²")
    print(f"Bounding Box:")
    print(f"  Min: ({a.bounding_box_min[0]:.4f}, {a.bounding_box_min[1]:.4f}, {a.bounding_box_min[2]:.4f})")
    print(f"  Max: ({a.bounding_box_max[0]:.4f}, {a.bounding_box_max[1]:.4f}, {a.bounding_box_max[2]:.4f})")
    print(f"  Size: {a.bounding_box_size[0]:.4f} x {a.bounding_box_size[1]:.4f} x {a.bounding_box_size[2]:.4f}")
    print(f"Euler Number: {a.euler_number}")
    print(f"Degenerate Faces: {a.degenerate_face_count}")

    if args.regions:
        print(f"\nDetected Regions:")
        regions = model.auto_detect_regions()
        for r in regions[:20]:
            print(f"  {r.name}: area={r.area:.4g}, normal=[{r.normal_avg[0]:.2f}, {r.normal_avg[1]:.2f}, {r.normal_avg[2]:.2f}]")

        openings = model.detect_openings()
        if openings:
            print(f"\nSuggested Openings (Inlets/Outlets):")
            for o in openings:
                print(f"  {o.name}: area={o.area:.4g}, normal=[{o.normal_avg[0]:.2f}, {o.normal_avg[1]:.2f}, {o.normal_avg[2]:.2f}]")


def cmd_gpu_check(args):
    """Check GPU/acceleration availability."""
    import shutil
    import subprocess
    from pyopenfoam.platform import get_platform_info, Platform

    info = get_platform_info()

    print("Acceleration Check")
    print("=" * 40)
    print(f"Platform: {info.platform.value}")
    print(f"Architecture: {info.architecture.value}")
    if info.chip_name:
        print(f"Chip: {info.chip_name}")
    print(f"CPU Cores: {info.cpu_cores}")
    if info.memory_gb:
        print(f"Memory: {info.memory_gb:.1f} GB")

    print()

    # macOS / Apple Silicon
    if info.platform == Platform.MACOS:
        if info.is_apple_silicon:
            print("Apple Silicon: yes")
            print("Accelerate Framework: available (CPU-optimized BLAS/LAPACK/sparse)")
            from pyopenfoam.platform import get_recommended_processors
            print(f"Recommended threads: {get_recommended_processors()}")
        else:
            print("Apple Silicon: no (Intel Mac)")
            print("Accelerate Framework: available")
    else:
        # NVIDIA
        if shutil.which("nvidia-smi"):
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode == 0:
                    print(f"NVIDIA GPU: {result.stdout.strip()}")
                else:
                    print("NVIDIA GPU: driver issue")
            except Exception:
                print("NVIDIA GPU: detection failed")
        else:
            print("NVIDIA GPU: not found")

        # AMD
        if shutil.which("rocm-smi"):
            print("AMD GPU: ROCm detected")
        else:
            print("AMD GPU: not found")

    # OpenFOAM
    print()
    print(f"OpenFOAM: {info.openfoam_install.value}")
    if info.openfoam_version:
        print(f"OpenFOAM version: {info.openfoam_version}")
    if info.openfoam_env_cmd:
        print(f"Environment: {info.openfoam_env_cmd}")
    print(f"MPI: {'available' if info.has_mpi else 'not found'}")

    # GPU libraries (only on Linux)
    if info.platform != Platform.MACOS:
        from pyopenfoam.gpu import _check_library
        print()
        print("GPU Libraries:")
        for lib in ["libamgx4Foam", "libpetsc4Foam", "libOGL", "libFOAM2CSR"]:
            status = "found" if _check_library(lib) else "not found"
            print(f"  {lib}: {status}")

    # Auto-detect recommendation
    print()
    from pyopenfoam.gpu import GPUConfig
    config = GPUConfig.auto_detect()
    if config.enabled:
        print(f"Recommendation: Use {config.backend.value} backend")
    else:
        print("Recommendation: CPU-only execution (no acceleration backends detected)")

    # Installation instructions if OpenFOAM not found
    if info.openfoam_install.value == "not_found":
        print()
        from pyopenfoam.platform import get_install_instructions
        print(get_install_instructions())


if __name__ == "__main__":
    main()
