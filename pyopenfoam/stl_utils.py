"""STL file loading, validation, analysis, and manipulation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class STLRegion:
    """A named region/surface on an STL model used for boundary assignment."""

    name: str
    face_indices: np.ndarray
    centroid: np.ndarray
    normal_avg: np.ndarray
    area: float

    def __repr__(self) -> str:
        return f"STLRegion(name={self.name!r}, faces={len(self.face_indices)}, area={self.area:.4f})"


@dataclass
class STLAnalysis:
    """Analysis results for an STL model."""

    is_watertight: bool
    volume: Optional[float]
    surface_area: float
    bounding_box_min: np.ndarray
    bounding_box_max: np.ndarray
    bounding_box_size: np.ndarray
    center_of_mass: Optional[np.ndarray]
    num_faces: int
    num_vertices: int
    euler_number: int
    has_degenerate_faces: bool
    degenerate_face_count: int


class STLModel:
    """Load, validate, analyze, and manipulate STL models for OpenFOAM meshing."""

    def __init__(self, filepath: str | Path):
        import trimesh

        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"STL file not found: {self.filepath}")

        self.mesh: trimesh.Trimesh = trimesh.load(
            str(self.filepath), file_type="stl", force="mesh"
        )
        self._regions: list[STLRegion] = []
        self._analysis: Optional[STLAnalysis] = None

    @property
    def analysis(self) -> STLAnalysis:
        """Lazy-compute and cache analysis results."""
        if self._analysis is None:
            self._analysis = self._analyze()
        return self._analysis

    @property
    def regions(self) -> list[STLRegion]:
        return list(self._regions)

    def _analyze(self) -> STLAnalysis:
        mesh = self.mesh
        face_areas = mesh.area_faces
        degenerate = face_areas < 1e-12
        degenerate_count = int(np.sum(degenerate))

        volume = None
        center_of_mass = None
        if mesh.is_watertight:
            volume = float(mesh.volume)
            center_of_mass = np.array(mesh.center_mass)

        bounds = mesh.bounds
        return STLAnalysis(
            is_watertight=mesh.is_watertight,
            volume=volume,
            surface_area=float(mesh.area),
            bounding_box_min=bounds[0],
            bounding_box_max=bounds[1],
            bounding_box_size=bounds[1] - bounds[0],
            center_of_mass=center_of_mass,
            num_faces=len(mesh.faces),
            num_vertices=len(mesh.vertices),
            euler_number=int(mesh.euler_number),
            has_degenerate_faces=degenerate_count > 0,
            degenerate_face_count=degenerate_count,
        )

    def auto_detect_regions(self, angle_threshold: float = 45.0) -> list[STLRegion]:
        """Detect flat/planar regions on the model surface by face normal clustering.

        Useful for auto-suggesting inlet/outlet/wall boundaries.
        """
        import trimesh

        # Use trimesh facet detection (groups of coplanar adjacent faces)
        facets = self.mesh.facets
        facet_normals = self.mesh.facet_normals
        facet_areas = self.mesh.facet_areas

        self._regions = []
        for i, (face_indices, normal, area) in enumerate(
            zip(facets, facet_normals, facet_areas)
        ):
            centroids = self.mesh.triangles_center[face_indices]
            centroid = centroids.mean(axis=0)
            region = STLRegion(
                name=f"region_{i}",
                face_indices=np.array(face_indices),
                centroid=centroid,
                normal_avg=normal,
                area=float(area),
            )
            self._regions.append(region)

        # Sort by area descending so the largest regions come first
        self._regions.sort(key=lambda r: r.area, reverse=True)
        return self._regions

    def detect_openings(self, min_area_fraction: float = 0.001) -> list[STLRegion]:
        """Detect potential inlet/outlet openings based on flat regions with
        normals aligned to principal axes.

        Returns regions sorted by likelihood of being an inlet/outlet.
        """
        if not self._regions:
            self.auto_detect_regions()

        total_area = self.analysis.surface_area
        min_area = total_area * min_area_fraction
        axis_normals = np.array([
            [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0],
            [0, 0, 1], [0, 0, -1],
        ])

        openings = []
        for region in self._regions:
            if region.area < min_area:
                continue
            # Check if normal is roughly axis-aligned
            dots = np.abs(np.dot(axis_normals, region.normal_avg))
            if np.max(dots) > 0.9:  # Within ~25 degrees of an axis
                openings.append(region)

        return openings

    def create_named_region(self, name: str, face_indices: list[int] | np.ndarray) -> STLRegion:
        """Manually define a named region from face indices."""
        face_indices = np.asarray(face_indices)
        centroids = self.mesh.triangles_center[face_indices]
        normals = self.mesh.face_normals[face_indices]
        areas = self.mesh.area_faces[face_indices]

        centroid = centroids.mean(axis=0)
        normal_avg = normals.mean(axis=0)
        norm = np.linalg.norm(normal_avg)
        if norm > 0:
            normal_avg /= norm
        area = float(areas.sum())

        region = STLRegion(
            name=name,
            face_indices=face_indices,
            centroid=centroid,
            normal_avg=normal_avg,
            area=area,
        )
        self._regions.append(region)
        return region

    def create_region_by_normal(
        self, name: str, normal: tuple[float, float, float], tolerance: float = 0.2
    ) -> STLRegion:
        """Create a region from all faces whose normals are within tolerance of the given direction."""
        target = np.array(normal, dtype=float)
        target /= np.linalg.norm(target)

        dots = np.dot(self.mesh.face_normals, target)
        mask = dots > (1.0 - tolerance)
        face_indices = np.where(mask)[0]

        if len(face_indices) == 0:
            raise ValueError(
                f"No faces found with normal near {normal} (tolerance={tolerance})"
            )
        return self.create_named_region(name, face_indices)

    def create_region_by_bounds(
        self, name: str, bounds_min: tuple, bounds_max: tuple
    ) -> STLRegion:
        """Create a region from all faces whose centroids fall within a bounding box."""
        bmin = np.array(bounds_min)
        bmax = np.array(bounds_max)
        centroids = self.mesh.triangles_center
        mask = np.all((centroids >= bmin) & (centroids <= bmax), axis=1)
        face_indices = np.where(mask)[0]

        if len(face_indices) == 0:
            raise ValueError(f"No faces found within bounds {bounds_min} to {bounds_max}")
        return self.create_named_region(name, face_indices)

    def export_multi_region_stl(self, output_dir: str | Path) -> dict[str, Path]:
        """Export the model as separate STL files per named region.

        Required by snappyHexMesh for multi-region boundary assignment.
        Returns mapping of region_name -> filepath.
        """
        import trimesh

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        exported = {}

        if not self._regions:
            # Export as single file
            dest = output_dir / self.filepath.name
            self.mesh.export(str(dest))
            exported[self.filepath.stem] = dest
            return exported

        # Export each region as a separate STL
        for region in self._regions:
            submesh = self.mesh.submesh([region.face_indices], append=True)
            dest = output_dir / f"{region.name}.stl"
            submesh.export(str(dest))
            exported[region.name] = dest

        # Also export the complete model
        dest = output_dir / self.filepath.name
        self.mesh.export(str(dest))
        exported["_complete"] = dest

        return exported

    def repair(self) -> "STLModel":
        """Attempt to repair common STL issues (degenerate faces, normals)."""
        import trimesh

        self.mesh.remove_degenerate_faces()
        self.mesh.remove_duplicate_faces()
        self.mesh.remove_unreferenced_vertices()
        self.mesh.fix_normals()
        self._analysis = None  # Reset cached analysis
        return self

    def scale(self, factor: float) -> "STLModel":
        """Scale the model uniformly."""
        self.mesh.apply_scale(factor)
        self._analysis = None
        return self

    def translate(self, offset: tuple[float, float, float]) -> "STLModel":
        """Translate the model."""
        self.mesh.apply_translation(offset)
        self._analysis = None
        return self

    def center(self) -> "STLModel":
        """Center the model at the origin."""
        centroid = self.mesh.centroid
        self.mesh.apply_translation(-centroid)
        self._analysis = None
        return self

    def to_meters(self, current_unit: str) -> "STLModel":
        """Convert model units to meters."""
        conversions = {
            "mm": 0.001,
            "cm": 0.01,
            "in": 0.0254,
            "ft": 0.3048,
            "m": 1.0,
        }
        if current_unit not in conversions:
            raise ValueError(f"Unknown unit: {current_unit}. Use one of {list(conversions.keys())}")
        return self.scale(conversions[current_unit])

    def checksum(self) -> str:
        """Return a hash of the model geometry for cache/change detection."""
        data = self.mesh.vertices.tobytes() + self.mesh.faces.tobytes()
        return hashlib.sha256(data).hexdigest()[:16]

    def get_face_data_for_viewer(self) -> dict:
        """Return geometry data formatted for Three.js visualization."""
        vertices = self.mesh.vertices.flatten().tolist()
        normals = self.mesh.vertex_normals.flatten().tolist()
        faces = self.mesh.faces.flatten().tolist()
        bounds = {
            "min": self.mesh.bounds[0].tolist(),
            "max": self.mesh.bounds[1].tolist(),
        }
        return {
            "vertices": vertices,
            "normals": normals,
            "faces": faces,
            "bounds": bounds,
            "num_faces": len(self.mesh.faces),
            "num_vertices": len(self.mesh.vertices),
        }

    def get_region_data_for_viewer(self) -> list[dict]:
        """Return region data formatted for the web viewer."""
        return [
            {
                "name": r.name,
                "face_indices": r.face_indices.tolist(),
                "centroid": r.centroid.tolist(),
                "normal": r.normal_avg.tolist(),
                "area": r.area,
            }
            for r in self._regions
        ]

    def __repr__(self) -> str:
        a = self.analysis
        return (
            f"STLModel({self.filepath.name}, "
            f"faces={a.num_faces}, "
            f"watertight={a.is_watertight}, "
            f"size={a.bounding_box_size})"
        )
