"""API routes for simulation results and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from pyopenfoam.postprocess import ResultsProcessor

router = APIRouter()


def _get_processor(sim_id: str) -> ResultsProcessor:
    """Get a ResultsProcessor for a simulation."""
    from server.api.simulations import _simulations

    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")

    case_dir = Path(_simulations[sim_id]["case_dir"])
    return ResultsProcessor(case_dir)


@router.get("/{sim_id}/summary")
async def get_results_summary(sim_id: str):
    """Get a summary of simulation results."""
    processor = _get_processor(sim_id)
    return processor.to_dict()


@router.get("/{sim_id}/metrics")
async def get_metrics(sim_id: str):
    """Get extracted simulation metrics (for optimization pipelines)."""
    processor = _get_processor(sim_id)
    return processor.extract_metrics()


@router.get("/{sim_id}/field_stats")
async def get_field_stats(
    sim_id: str,
    field_name: Optional[str] = None,
    time_step: Optional[float] = None,
):
    """Get field statistics."""
    processor = _get_processor(sim_id)
    if field_name:
        stats = processor.get_field_stats(field_name, time_step)
        return {
            "name": stats.name,
            "min": stats.min_value,
            "max": stats.max_value,
            "mean": stats.mean_value,
            "std": stats.std_value,
            "is_vector": stats.is_vector,
        }
    all_stats = processor.get_all_field_stats(time_step)
    return {
        name: {
            "min": s.min_value,
            "max": s.max_value,
            "mean": s.mean_value,
            "std": s.std_value,
            "is_vector": s.is_vector,
        }
        for name, s in all_stats.items()
    }


@router.get("/{sim_id}/residuals")
async def get_residual_history(sim_id: str):
    """Get residual convergence history from solver log."""
    processor = _get_processor(sim_id)
    return processor.read_residuals_from_log()


@router.get("/{sim_id}/forces")
async def get_forces(sim_id: str):
    """Get force coefficient history."""
    processor = _get_processor(sim_id)
    forces = processor.read_force_coefficients()
    if forces is None:
        return {"error": "No force coefficient data available"}
    return {
        "time": forces.time,
        "cd": forces.cd,
        "cl": forces.cl,
        "cm": forces.cm,
    }


@router.get("/{sim_id}/residual_plot")
async def get_residual_plot(sim_id: str):
    """Generate and return a residual convergence plot."""
    processor = _get_processor(sim_id)
    plot_path = processor.generate_residual_plot()
    if plot_path and plot_path.exists():
        return FileResponse(str(plot_path), media_type="image/png")
    raise HTTPException(status_code=404, detail="Could not generate residual plot")


@router.get("/{sim_id}/field_plot")
async def get_field_plot(
    sim_id: str,
    field_name: str = "p",
    plane: str = "z",
    time_step: Optional[float] = None,
):
    """Generate and return a 2D slice plot of a field."""
    processor = _get_processor(sim_id)

    from server.api.simulations import _simulations
    case_dir = Path(_simulations[sim_id]["case_dir"])

    # Convert to VTK first
    from pyopenfoam.runner import SimulationRunner
    try:
        runner = SimulationRunner(case_dir)
        runner.convert_to_vtk()
    except Exception:
        pass

    plot_path = processor.generate_field_plot(
        field_name=field_name,
        plane_normal=plane,
        time_step=time_step,
    )
    if plot_path and plot_path.exists():
        return FileResponse(str(plot_path), media_type="image/png")
    raise HTTPException(status_code=404, detail="Could not generate field plot")


@router.get("/{sim_id}/viewer_data")
async def get_viewer_data(
    sim_id: str,
    field_name: str = "p",
    time_step: Optional[float] = None,
):
    """Get 3D data for the Three.js web viewer."""
    processor = _get_processor(sim_id)

    # Ensure VTK conversion
    from server.api.simulations import _simulations
    case_dir = Path(_simulations[sim_id]["case_dir"])
    try:
        from pyopenfoam.runner import SimulationRunner
        runner = SimulationRunner(case_dir)
        runner.convert_to_vtk()
    except Exception:
        pass

    return processor.get_viewer_data(field_name, time_step)


@router.get("/{sim_id}/export")
async def export_results(sim_id: str, format: str = "zip"):
    """Export simulation results as a downloadable file."""
    from server.api.simulations import _simulations

    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")

    case_dir = Path(_simulations[sim_id]["case_dir"])

    if format == "zip":
        from pyopenfoam.runner import SimulationRunner
        runner = SimulationRunner(case_dir)
        zip_path = runner.export_results_zip()
        return FileResponse(
            str(zip_path),
            media_type="application/zip",
            filename=f"{case_dir.name}_results.zip",
        )
    elif format == "vtk":
        from pyopenfoam.runner import SimulationRunner
        runner = SimulationRunner(case_dir)
        vtk_dir = runner.convert_to_vtk()
        # Zip the VTK directory
        import shutil
        zip_path = case_dir.parent / f"{case_dir.name}_vtk"
        shutil.make_archive(str(zip_path), "zip", str(vtk_dir))
        return FileResponse(
            f"{zip_path}.zip",
            media_type="application/zip",
            filename=f"{case_dir.name}_vtk.zip",
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unknown export format: {format}")
