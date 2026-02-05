"""Example: Basic simulation workflow using PyOpenFOAM.

Demonstrates loading an STL, configuring a case, running the simulation,
and extracting results - all from Python.
"""

from pyopenfoam import (
    CaseBuilder,
    SimulationType,
    BoundaryCondition,
    BoundaryType,
    STLModel,
    MeshConfig,
    SolverConfig,
    SolverPreset,
    GPUConfig,
    SimulationRunner,
    ResultsProcessor,
)


def main():
    # ── Step 1: Load and inspect the STL model ───────────────────
    model = STLModel("path/to/your/model.stl")
    model.repair()  # Fix degenerate faces, normals, etc.

    analysis = model.analysis
    print(f"Model: {model}")
    print(f"  Watertight: {analysis.is_watertight}")
    print(f"  Volume: {analysis.volume}")
    print(f"  Surface area: {analysis.surface_area}")
    print(f"  Bounding box: {analysis.bounding_box_size}")

    # Auto-detect flat regions and potential openings
    regions = model.auto_detect_regions()
    openings = model.detect_openings()
    print(f"  Detected {len(regions)} regions, {len(openings)} potential openings")

    # ── Step 2: Configure the simulation ──────────────────────────
    # Option A: Let CaseBuilder auto-configure based on simulation type
    builder = CaseBuilder(
        name="my_simulation",
        stl_model=model,
        simulation_type=SimulationType.EXTERNAL_AERODYNAMICS,
    )

    # Option B: Fine-tune solver settings
    builder.solver_config.end_time = 500
    builder.solver_config.write_interval = 50

    # ── Step 3: Define boundary conditions ────────────────────────
    builder.add_boundary(BoundaryCondition(
        patch_name="inlet",
        boundary_type=BoundaryType.INLET_VELOCITY,
        velocity=(10, 0, 0),       # 10 m/s in X direction
        turbulent_intensity=0.05,
        turbulent_length_scale=0.01,
    ))

    builder.add_boundary(BoundaryCondition(
        patch_name="outlet",
        boundary_type=BoundaryType.OUTLET_PRESSURE,
        pressure=0,
    ))

    # Walls are automatically applied to unnamed STL surfaces

    # ── Step 4: Optional - Enable GPU acceleration ────────────────
    # Auto-detect GPU
    builder.auto_detect_gpu()
    # Or manually: builder.set_gpu(enabled=True, backend="amgx")

    # ── Step 5: Build the case ────────────────────────────────────
    issues = builder.validate()
    for issue in issues:
        print(f"  {issue}")

    case_path = builder.build("./cases")
    print(f"\nCase built at: {case_path}")

    # ── Step 6: Run the simulation ────────────────────────────────
    runner = SimulationRunner(
        case_dir=case_path,
        log_callback=lambda msg: print(f"  {msg}"),
    )

    # Run mesh generation
    runner.run_meshing()

    # Run the solver
    progress = runner.run_solver()
    print(f"\nSimulation {progress.status.value}")
    print(f"  Wall time: {progress.wall_time_seconds:.1f}s")

    # ── Step 7: Analyze results ───────────────────────────────────
    processor = ResultsProcessor(case_path)

    # Get metrics (suitable for optimization pipelines)
    metrics = processor.extract_metrics()
    print("\nMetrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6g}")

    # Generate plots
    residual_plot = processor.generate_residual_plot()
    print(f"\nResidual plot: {residual_plot}")

    # Convert to VTK for ParaView
    vtk_dir = runner.convert_to_vtk()
    print(f"VTK files: {vtk_dir}")

    # Export as ZIP
    zip_path = runner.export_results_zip()
    print(f"Results ZIP: {zip_path}")


if __name__ == "__main__":
    main()
