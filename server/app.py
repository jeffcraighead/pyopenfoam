"""FastAPI web server for the PyOpenFOAM simulation platform."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.api.models import router as models_router
from server.api.cases import router as cases_router
from server.api.simulations import router as simulations_router
from server.api.results import router as results_router

# Application state
UPLOAD_DIR = Path(tempfile.gettempdir()) / "pyopenfoam" / "uploads"
CASES_DIR = Path(tempfile.gettempdir()) / "pyopenfoam" / "cases"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CASES_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="PyOpenFOAM",
    description="OpenFOAM simulation platform with GPU acceleration and design optimization",
    version="0.1.0",
)

# Mount static files for the web UI
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Include API routers
app.include_router(models_router, prefix="/api/models", tags=["models"])
app.include_router(cases_router, prefix="/api/cases", tags=["cases"])
app.include_router(simulations_router, prefix="/api/simulations", tags=["simulations"])
app.include_router(results_router, prefix="/api/results", tags=["results"])


@app.get("/")
async def root():
    """Serve the web UI."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "PyOpenFOAM API", "docs": "/docs"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    from pyopenfoam.platform import get_platform_info, Platform
    from pyopenfoam.gpu import GPUConfig

    info = get_platform_info()
    openfoam_available = info.openfoam_install.value != "not_found"

    gpu_config = GPUConfig.auto_detect()

    return {
        "status": "ok",
        "platform": info.platform.value,
        "architecture": info.architecture.value,
        "is_apple_silicon": info.is_apple_silicon,
        "openfoam_available": openfoam_available,
        "openfoam_install": info.openfoam_install.value,
        "openfoam_version": info.openfoam_version,
        "acceleration_available": gpu_config.enabled,
        "acceleration_backend": gpu_config.backend.value,
    }


@app.get("/api/config")
async def get_config():
    """Return available simulation types, boundary types, solver presets."""
    from pyopenfoam.boundaries import BoundaryType
    from pyopenfoam.solvers import SolverPreset, TurbulenceModel
    from pyopenfoam.case import SimulationType
    from pyopenfoam.gpu import GPUBackend

    return {
        "simulation_types": [{"value": st.value, "label": st.value.replace("_", " ").title()} for st in SimulationType],
        "boundary_types": [{"value": bt.value, "label": bt.value.replace("_", " ").title()} for bt in BoundaryType],
        "solver_presets": [{"value": sp.value, "label": sp.value.replace("_", " ").title()} for sp in SolverPreset],
        "turbulence_models": [{"value": tm.value, "label": tm.value} for tm in TurbulenceModel],
        "gpu_backends": [{"value": gb.value, "label": gb.value.replace("_", " ").upper()} for gb in GPUBackend],
    }


# WebSocket for real-time simulation progress
active_connections: dict[str, WebSocket] = {}


@app.websocket("/ws/simulation/{simulation_id}")
async def simulation_progress(websocket: WebSocket, simulation_id: str):
    """WebSocket endpoint for real-time simulation progress updates."""
    await websocket.accept()
    active_connections[simulation_id] = websocket
    try:
        while True:
            # Keep connection alive, receive any client messages
            data = await websocket.receive_text()
            if data == "cancel":
                # Handle cancellation
                from server.api.simulations import cancel_simulation
                await cancel_simulation(simulation_id)
    except WebSocketDisconnect:
        active_connections.pop(simulation_id, None)


async def broadcast_progress(simulation_id: str, progress: dict):
    """Send progress update to connected WebSocket clients."""
    ws = active_connections.get(simulation_id)
    if ws:
        try:
            await ws.send_json(progress)
        except Exception:
            active_connections.pop(simulation_id, None)


def start_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run("server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    start_server()
