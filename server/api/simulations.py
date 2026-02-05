"""API routes for simulation execution and monitoring."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from pyopenfoam.runner import SimulationRunner, SimulationStatus

router = APIRouter()

# Active simulations
_simulations: dict[str, dict] = {}
_runners: dict[str, SimulationRunner] = {}


class RunSpec(BaseModel):
    case_id: str
    gpu_enabled: bool = False


@router.post("/run")
async def run_simulation(spec: RunSpec):
    """Start a simulation from a configured case."""
    from server.api.cases import _cases

    if spec.case_id not in _cases:
        raise HTTPException(status_code=404, detail="Case not found")

    case_info = _cases[spec.case_id]
    case_dir = Path(case_info["case_dir"])

    sim_id = str(uuid.uuid4())[:8]

    def log_callback(msg: str):
        if sim_id in _simulations:
            _simulations[sim_id].setdefault("log", []).append(msg)

    def progress_callback(progress):
        if sim_id in _simulations:
            _simulations[sim_id]["progress"] = {
                "status": progress.status.value,
                "current_time": progress.current_time,
                "end_time": progress.end_time,
                "progress_fraction": progress.progress_fraction,
                "message": progress.message,
                "wall_time_seconds": progress.wall_time_seconds,
                "mesh_cells": progress.mesh_cells,
            }
            # Send WebSocket update
            try:
                from server.app import broadcast_progress
                asyncio.get_event_loop().create_task(
                    broadcast_progress(sim_id, _simulations[sim_id]["progress"])
                )
            except Exception:
                pass

    runner = SimulationRunner(
        case_dir=case_dir,
        log_callback=log_callback,
        progress_callback=progress_callback,
    )
    _runners[sim_id] = runner

    sim_info = {
        "id": sim_id,
        "case_id": spec.case_id,
        "case_dir": str(case_dir),
        "status": "starting",
        "progress": {},
        "log": [],
    }
    _simulations[sim_id] = sim_info

    # Run asynchronously
    asyncio.get_event_loop().run_in_executor(None, _run_simulation, sim_id, runner)

    return sim_info


def _run_simulation(sim_id: str, runner: SimulationRunner):
    """Execute simulation in background thread."""
    try:
        progress = runner.run_full()
        if sim_id in _simulations:
            _simulations[sim_id]["status"] = progress.status.value
            _simulations[sim_id]["progress"] = {
                "status": progress.status.value,
                "current_time": progress.current_time,
                "end_time": progress.end_time,
                "progress_fraction": progress.progress_fraction,
                "wall_time_seconds": progress.wall_time_seconds,
                "mesh_cells": progress.mesh_cells,
            }
    except Exception as e:
        if sim_id in _simulations:
            _simulations[sim_id]["status"] = "failed"
            _simulations[sim_id]["error"] = str(e)


@router.get("/{sim_id}")
async def get_simulation(sim_id: str):
    """Get simulation status and progress."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")
    return _simulations[sim_id]


@router.get("/{sim_id}/log")
async def get_simulation_log(sim_id: str):
    """Get simulation log output."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")

    runner = _runners.get(sim_id)
    if runner:
        return {"log": runner.get_log()}
    return {"log": "\n".join(_simulations[sim_id].get("log", []))}


@router.get("/{sim_id}/residuals")
async def get_residuals(sim_id: str):
    """Get residual history for a running/completed simulation."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")

    runner = _runners.get(sim_id)
    if runner:
        return {"residuals": runner.get_residual_history()}
    return {"residuals": {}}


@router.post("/{sim_id}/cancel")
async def cancel_simulation(sim_id: str):
    """Cancel a running simulation."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail="Simulation not found")

    runner = _runners.get(sim_id)
    if runner:
        runner.cancel()
        _simulations[sim_id]["status"] = "cancelled"
    return {"status": "cancelled"}


@router.get("/")
async def list_simulations():
    """List all simulations."""
    return list(_simulations.values())
