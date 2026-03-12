"""API routes for STL model management."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from pyopenfoam.stl_utils import STLModel

router = APIRouter()

# In-memory model store (production would use a database)
_models: dict[str, dict] = {}

import tempfile
UPLOAD_DIR = Path(tempfile.gettempdir()) / "pyopenfoam" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_model(file: UploadFile = File(...)):
    """Upload an STL file and return analysis results."""
    if not file.filename or not file.filename.lower().endswith(".stl"):
        raise HTTPException(status_code=400, detail="Only .stl files are accepted")

    model_id = str(uuid.uuid4())[:8]
    upload_path = UPLOAD_DIR / f"{model_id}_{file.filename}"

    with open(upload_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        stl_model = STLModel(upload_path)
        stl_model.repair()
        analysis = stl_model.analysis

        # Auto-detect regions
        regions = stl_model.auto_detect_regions()
        openings = stl_model.detect_openings()

        model_info = {
            "id": model_id,
            "filename": file.filename,
            "filepath": str(upload_path),
            "analysis": {
                "is_watertight": analysis.is_watertight,
                "volume": analysis.volume,
                "surface_area": analysis.surface_area,
                "bounding_box_min": analysis.bounding_box_min.tolist(),
                "bounding_box_max": analysis.bounding_box_max.tolist(),
                "bounding_box_size": analysis.bounding_box_size.tolist(),
                "num_faces": analysis.num_faces,
                "num_vertices": analysis.num_vertices,
                "has_degenerate_faces": analysis.has_degenerate_faces,
            },
            "regions": [
                {
                    "name": r.name,
                    "centroid": r.centroid.tolist(),
                    "normal": r.normal_avg.tolist(),
                    "area": r.area,
                }
                for r in regions[:20]  # Limit to top 20 regions
            ],
            "suggested_openings": [
                {
                    "name": r.name,
                    "centroid": r.centroid.tolist(),
                    "normal": r.normal_avg.tolist(),
                    "area": r.area,
                }
                for r in openings
            ],
        }

        _models[model_id] = model_info
        return model_info

    except Exception as e:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to process STL: {str(e)}")


@router.get("/{model_id}")
async def get_model(model_id: str):
    """Get model info by ID."""
    if model_id not in _models:
        raise HTTPException(status_code=404, detail="Model not found")
    return _models[model_id]


@router.get("/{model_id}/geometry")
async def get_model_geometry(model_id: str):
    """Get model geometry data for Three.js viewer."""
    if model_id not in _models:
        raise HTTPException(status_code=404, detail="Model not found")

    filepath = _models[model_id]["filepath"]
    stl_model = STLModel(filepath)
    return stl_model.get_face_data_for_viewer()


@router.post("/{model_id}/regions")
async def create_region(model_id: str, region: dict):
    """Create a named region on the model."""
    if model_id not in _models:
        raise HTTPException(status_code=404, detail="Model not found")

    filepath = _models[model_id]["filepath"]
    stl_model = STLModel(filepath)

    method = region.get("method", "normal")
    name = region.get("name", f"region_{len(_models[model_id].get('custom_regions', []))}")

    try:
        if method == "normal":
            normal = tuple(region["normal"])
            tolerance = region.get("tolerance", 0.2)
            stl_region = stl_model.create_region_by_normal(name, normal, tolerance)
        elif method == "bounds":
            bounds_min = tuple(region["bounds_min"])
            bounds_max = tuple(region["bounds_max"])
            stl_region = stl_model.create_region_by_bounds(name, bounds_min, bounds_max)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown method: {method}")

        result = {
            "name": stl_region.name,
            "centroid": stl_region.centroid.tolist(),
            "normal": stl_region.normal_avg.tolist(),
            "area": stl_region.area,
            "num_faces": len(stl_region.face_indices),
        }

        _models[model_id].setdefault("custom_regions", []).append(result)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/")
async def list_models():
    """List all uploaded models."""
    return list(_models.values())


@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """Delete an uploaded model."""
    if model_id not in _models:
        raise HTTPException(status_code=404, detail="Model not found")

    filepath = Path(_models[model_id]["filepath"])
    filepath.unlink(missing_ok=True)
    del _models[model_id]
    return {"status": "deleted"}
