"""Mesh generation configuration for blockMesh and snappyHexMesh."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class MeshConfig:
    """Configuration for OpenFOAM mesh generation.

    Controls both the background mesh (blockMesh) and the surface-conforming
    mesh (snappyHexMesh).
    """

    # Background mesh (blockMesh) parameters
    domain_min: tuple[float, float, float] = (-1, -1, -1)
    domain_max: tuple[float, float, float] = (1, 1, 1)
    cells_x: int = 20
    cells_y: int = 20
    cells_z: int = 20

    # snappyHexMesh controls
    castellated_mesh: bool = True
    snap: bool = True
    add_layers: bool = True

    # Refinement
    surface_refinement_min: int = 2
    surface_refinement_max: int = 3
    feature_refinement_level: int = 3
    resolve_feature_angle: float = 30.0
    refinement_regions: list[dict] = field(default_factory=list)

    # Snapping
    n_smooth_patch: int = 3
    snap_tolerance: float = 2.0
    n_solve_iter: int = 100
    n_relax_iter: int = 5
    n_feature_snap_iter: int = 10

    # Layer addition
    n_surface_layers: int = 3
    expansion_ratio: float = 1.2
    final_layer_thickness: float = 0.5
    min_thickness: float = 0.1

    # Quality
    max_non_ortho: float = 65.0
    max_boundary_skewness: float = 20.0
    max_internal_skewness: float = 4.0
    min_vol: float = 1e-13
    min_tet_quality: float = 1e-9
    n_smooth_scale: int = 4
    error_reduction: float = 0.75

    # Location in mesh (point that must be inside the mesh domain)
    location_in_mesh: Optional[tuple[float, float, float]] = None

    def auto_configure_from_stl(self, stl_model) -> "MeshConfig":
        """Auto-configure mesh parameters based on an STL model's geometry."""
        analysis = stl_model.analysis
        bbox_min = analysis.bounding_box_min
        bbox_max = analysis.bounding_box_max
        bbox_size = analysis.bounding_box_size

        # Add padding around the model (2x bounding box for external flow,
        # tight for internal flow)
        padding = bbox_size * 1.5
        self.domain_min = tuple(bbox_min - padding)
        self.domain_max = tuple(bbox_max + padding)

        # Aim for ~5mm base cell size or 50 cells across the largest dimension
        max_dim = float(np.max(bbox_size))
        target_cells = max(20, min(100, int(max_dim / 0.005)))

        cell_size = max_dim * 4 / target_cells  # domain is 4x model size
        self.cells_x = max(10, int((self.domain_max[0] - self.domain_min[0]) / cell_size))
        self.cells_y = max(10, int((self.domain_max[1] - self.domain_min[1]) / cell_size))
        self.cells_z = max(10, int((self.domain_max[2] - self.domain_min[2]) / cell_size))

        # Place location_in_mesh at domain center (for external flow)
        center = (bbox_min + bbox_max) / 2
        offset = bbox_size * 1.0
        self.location_in_mesh = tuple(center + offset)

        return self

    def auto_configure_internal(self, stl_model) -> "MeshConfig":
        """Auto-configure for internal flow (flow inside the geometry)."""
        analysis = stl_model.analysis
        bbox_min = analysis.bounding_box_min
        bbox_max = analysis.bounding_box_max
        bbox_size = analysis.bounding_box_size

        # Tight domain around the model
        padding = bbox_size * 0.1
        self.domain_min = tuple(bbox_min - padding)
        self.domain_max = tuple(bbox_max + padding)

        max_dim = float(np.max(bbox_size))
        target_cells = max(20, min(80, int(max_dim / 0.005)))
        cell_size = max_dim * 1.2 / target_cells

        self.cells_x = max(10, int((self.domain_max[0] - self.domain_min[0]) / cell_size))
        self.cells_y = max(10, int((self.domain_max[1] - self.domain_min[1]) / cell_size))
        self.cells_z = max(10, int((self.domain_max[2] - self.domain_min[2]) / cell_size))

        # Location in mesh should be inside the geometry
        if analysis.center_of_mass is not None:
            self.location_in_mesh = tuple(analysis.center_of_mass)
        else:
            self.location_in_mesh = tuple((bbox_min + bbox_max) / 2)

        return self

    def generate_block_mesh_dict(self) -> str:
        """Generate blockMeshDict content."""
        xmin, ymin, zmin = self.domain_min
        xmax, ymax, zmax = self.domain_max

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale   1;

vertices
(
    ({xmin} {ymin} {zmin})
    ({xmax} {ymin} {zmin})
    ({xmax} {ymax} {zmin})
    ({xmin} {ymax} {zmin})
    ({xmin} {ymin} {zmax})
    ({xmax} {ymin} {zmax})
    ({xmax} {ymax} {zmax})
    ({xmin} {ymax} {zmax})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({self.cells_x} {self.cells_y} {self.cells_z}) simpleGrading (1 1 1)
);

edges
(
);

boundary
(
    domainBounds
    {{
        type patch;
        faces
        (
            (0 4 7 3)
            (2 6 5 1)
            (1 5 4 0)
            (3 7 6 2)
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
);

mergePatchPairs
(
);
"""

    def generate_snappy_hex_mesh_dict(
        self, stl_files: dict[str, str], surface_refinements: Optional[dict[str, tuple[int, int]]] = None
    ) -> str:
        """Generate snappyHexMeshDict content.

        Args:
            stl_files: Mapping of region_name -> stl_filename.
            surface_refinements: Optional per-surface refinement levels {name: (min, max)}.
        """
        # Geometry entries
        geometry_entries = []
        for name, filename in stl_files.items():
            if name.startswith("_"):
                continue
            geometry_entries.append(f"""    {filename}
    {{
        type triSurfaceMesh;
        name {name};
    }}""")
        geometry_block = "\n".join(geometry_entries)

        # Feature edge entries
        feature_entries = []
        for name, filename in stl_files.items():
            if name.startswith("_"):
                continue
            emesh = filename.replace(".stl", ".eMesh")
            feature_entries.append(
                f"        {{ file \"{emesh}\"; level {self.feature_refinement_level}; }}"
            )
        features_block = "\n".join(feature_entries)

        # Surface refinement entries
        surface_entries = []
        for name in stl_files:
            if name.startswith("_"):
                continue
            if surface_refinements and name in surface_refinements:
                rmin, rmax = surface_refinements[name]
            else:
                rmin, rmax = self.surface_refinement_min, self.surface_refinement_max
            surface_entries.append(f"""        {name}
        {{
            level ({rmin} {rmax});
        }}""")
        surfaces_block = "\n".join(surface_entries)

        # Refinement regions
        region_entries = []
        for rr in self.refinement_regions:
            region_entries.append(f"""        {rr['name']}
        {{
            mode {rr.get('mode', 'inside')};
            levels (({rr.get('distance', 1.0)} {rr.get('level', 3)}));
        }}""")
        regions_block = "\n".join(region_entries)

        # Location in mesh
        loc = self.location_in_mesh or (0, 0, 0)

        # Layer surfaces
        layer_entries = []
        for name in stl_files:
            if name.startswith("_"):
                continue
            layer_entries.append(f"""        {name}
        {{
            nSurfaceLayers {self.n_surface_layers};
        }}""")
        layers_block = "\n".join(layer_entries)

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      snappyHexMeshDict;
}}

castellatedMesh {"true" if self.castellated_mesh else "false"};
snap            {"true" if self.snap else "false"};
addLayers       {"true" if self.add_layers else "false"};

geometry
{{
{geometry_block}
}};

castellatedMeshControls
{{
    maxLocalCells       1000000;
    maxGlobalCells      10000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;

    features
    (
{features_block}
    );

    refinementSurfaces
    {{
{surfaces_block}
    }};

    resolveFeatureAngle {self.resolve_feature_angle};

    refinementRegions
    {{
{regions_block}
    }};

    locationInMesh ({loc[0]} {loc[1]} {loc[2]});
    allowFreeStandingZoneFaces true;
}};

snapControls
{{
    nSmoothPatch    {self.n_smooth_patch};
    tolerance       {self.snap_tolerance};
    nSolveIter      {self.n_solve_iter};
    nRelaxIter      {self.n_relax_iter};
    nFeatureSnapIter {self.n_feature_snap_iter};
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}};

addLayersControls
{{
    relativeSizes   true;
    layers
    {{
{layers_block}
    }};
    expansionRatio  {self.expansion_ratio};
    finalLayerThickness {self.final_layer_thickness};
    minThickness    {self.min_thickness};
    nGrow           0;
    featureAngle    60;
    slipFeatureAngle 30;
    nRelaxIter      5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals  3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter      50;
}};

meshQualityControls
{{
    maxNonOrtho     {self.max_non_ortho};
    maxBoundarySkewness {self.max_boundary_skewness};
    maxInternalSkewness {self.max_internal_skewness};
    maxConcave      80;
    minVol          {self.min_vol};
    minTetQuality   {self.min_tet_quality};
    minArea         -1;
    minTwist        0.05;
    minDeterminant  0.001;
    minFaceWeight   0.05;
    minVolRatio     0.01;
    minTriangleTwist -1;
    nSmoothScale    {self.n_smooth_scale};
    errorReduction  {self.error_reduction};
}};

mergeTolerance 1e-6;
"""

    def generate_surface_feature_extract_dict(self, stl_files: dict[str, str]) -> str:
        """Generate surfaceFeatureExtractDict for edge feature extraction."""
        entries = []
        for name, filename in stl_files.items():
            if name.startswith("_"):
                continue
            entries.append(f"""    {filename}
    {{
        extractionMethod    extractFromSurface;
        extractFromSurfaceCoeffs
        {{
            includedAngle   150;
        }}
        subsetFeatures
        {{
            nonManifoldEdges    no;
            openEdges           yes;
        }}
    }}""")
        entries_block = "\n".join(entries)

        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      surfaceFeatureExtractDict;
}}

{entries_block}
"""

    def to_dict(self) -> dict:
        """Serialize for JSON/API."""
        return {
            "domain_min": list(self.domain_min),
            "domain_max": list(self.domain_max),
            "cells": [self.cells_x, self.cells_y, self.cells_z],
            "surface_refinement": [self.surface_refinement_min, self.surface_refinement_max],
            "feature_refinement_level": self.feature_refinement_level,
            "n_surface_layers": self.n_surface_layers,
            "add_layers": self.add_layers,
            "location_in_mesh": list(self.location_in_mesh) if self.location_in_mesh else None,
        }
