"""Example: Automated parameter sweep for aerodynamic optimization.

This script demonstrates how to use PyOpenFOAM's optimization tools to
explore a design space by varying inlet velocity and mesh refinement,
then analyzing drag coefficient.
"""

from pyopenfoam import (
    CaseBuilder,
    SimulationType,
    BoundaryCondition,
    BoundaryType,
    STLModel,
    SolverConfig,
    SolverPreset,
    DesignOptimizer,
    ParameterSpace,
)


def main():
    # Load your STL model
    model = STLModel("path/to/your/model.stl")
    model.repair()
    print(f"Model: {model}")

    # Create the base case configuration
    base_case = CaseBuilder(
        name="aero_sweep",
        stl_model=model,
        simulation_type=SimulationType.EXTERNAL_AERODYNAMICS,
    )

    # Add boundary conditions
    base_case.add_boundary(BoundaryCondition(
        patch_name="inlet",
        boundary_type=BoundaryType.INLET_VELOCITY,
        velocity=(10, 0, 0),
        turbulent_intensity=0.05,
    ))
    base_case.add_boundary(BoundaryCondition(
        patch_name="outlet",
        boundary_type=BoundaryType.OUTLET_PRESSURE,
        pressure=0,
    ))

    # Define the parameter space
    params = ParameterSpace()
    params.add("inlet_velocity", min_value=5, max_value=50, description="Inlet velocity magnitude (m/s)")
    params.add("turbulent_intensity", min_value=0.01, max_value=0.10, description="Turbulence intensity")
    params.add("mesh_refinement", min_value=2, max_value=5, step=1, description="Mesh refinement level")

    # Define the objective: minimize drag coefficient
    def objective(metrics):
        return metrics.get("cd_mean", float("inf"))

    # Create and run the optimizer
    optimizer = DesignOptimizer(
        base_case=base_case,
        parameter_space=params,
        objective_fn=objective,
        output_dir="./sweep_results",
        minimize=True,
    )

    # Run with Latin Hypercube sampling
    results = optimizer.run_study(
        n_trials=20,
        method="latin_hypercube",
        seed=42,
    )

    # Print results
    print(f"\nCompleted {len(results)} simulations")
    print(f"Successful: {sum(1 for r in results if r.success)}")

    best = optimizer.best_result
    if best:
        print(f"\nBest configuration:")
        print(f"  Parameters: {best.parameters}")
        print(f"  Drag coefficient: {objective(best.metrics):.6f}")

    # Export results
    optimizer.export_results(format="csv")
    optimizer.export_results(format="json")
    optimizer.generate_report()
    print("\nResults exported to ./sweep_results/")


if __name__ == "__main__":
    main()
