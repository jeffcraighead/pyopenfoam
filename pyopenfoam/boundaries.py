"""Boundary condition definitions for OpenFOAM fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union


class BoundaryType(str, Enum):
    """High-level boundary types that map to OpenFOAM BC specifications."""

    INLET_VELOCITY = "inlet_velocity"
    INLET_PRESSURE = "inlet_pressure"
    INLET_MASS_FLOW = "inlet_mass_flow"
    OUTLET_PRESSURE = "outlet_pressure"
    OUTLET_ZERO_GRADIENT = "outlet_zero_gradient"
    OUTLET_INLETOUTLET = "outlet_inletoutlet"
    WALL_NO_SLIP = "wall_no_slip"
    WALL_SLIP = "wall_slip"
    WALL_MOVING = "wall_moving"
    WALL_ROUGH = "wall_rough"
    SYMMETRY = "symmetry"
    CYCLIC = "cyclic"
    EMPTY = "empty"  # For 2D cases
    FREESTREAM = "freestream"
    CUSTOM = "custom"


VectorValue = tuple[float, float, float]
ScalarValue = float


@dataclass
class BoundaryCondition:
    """A boundary condition applied to a named patch.

    Attributes:
        patch_name: Name of the mesh patch this applies to.
        boundary_type: The high-level boundary type.
        velocity: Velocity vector (m/s) for velocity inlets or moving walls.
        pressure: Pressure value (Pa) for pressure boundaries.
        temperature: Temperature (K) for thermal simulations.
        mass_flow_rate: Mass flow rate (kg/s) for mass flow inlets.
        turbulent_intensity: Turbulence intensity (0-1) for inlet BCs.
        turbulent_length_scale: Turbulence length scale (m).
        wall_velocity: Velocity for moving wall BCs.
        roughness_height: Wall roughness height (m).
        roughness_constant: Wall roughness constant.
        custom_fields: Dict of field_name -> {type, value} for CUSTOM type.
    """

    patch_name: str
    boundary_type: BoundaryType
    velocity: Optional[VectorValue] = None
    pressure: Optional[float] = None
    temperature: Optional[float] = None
    mass_flow_rate: Optional[float] = None
    turbulent_intensity: Optional[float] = 0.05
    turbulent_length_scale: Optional[float] = None
    wall_velocity: Optional[VectorValue] = None
    roughness_height: Optional[float] = None
    roughness_constant: Optional[float] = 0.5
    custom_fields: Optional[dict] = None

    def get_field_bc(self, field_name: str) -> dict:
        """Generate the OpenFOAM boundary condition dict for a specific field.

        Returns dict with keys: type, value (optional), and other BC parameters.
        """
        generators = {
            "U": self._velocity_bc,
            "p": self._pressure_bc,
            "T": self._temperature_bc,
            "k": self._k_bc,
            "omega": self._omega_bc,
            "epsilon": self._epsilon_bc,
            "nut": self._nut_bc,
            "nuTilda": self._nutilda_bc,
        }

        if self.boundary_type == BoundaryType.CUSTOM and self.custom_fields:
            if field_name in self.custom_fields:
                return self.custom_fields[field_name]

        if field_name in generators:
            return generators[field_name]()

        # Default: zeroGradient for unknown fields
        return {"type": "zeroGradient"}

    def _velocity_bc(self) -> dict:
        bt = self.boundary_type
        if bt == BoundaryType.INLET_VELOCITY:
            return {
                "type": "fixedValue",
                "value": f"uniform ({self.velocity[0]} {self.velocity[1]} {self.velocity[2]})",
            }
        if bt == BoundaryType.INLET_PRESSURE:
            return {"type": "pressureInletOutletVelocity", "value": "uniform (0 0 0)"}
        if bt == BoundaryType.INLET_MASS_FLOW:
            return {
                "type": "flowRateInletVelocity",
                "massFlowRate": f"constant {self.mass_flow_rate}",
                "value": "uniform (0 0 0)",
            }
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.OUTLET_INLETOUTLET:
            return {
                "type": "inletOutlet",
                "inletValue": "uniform (0 0 0)",
                "value": "uniform (0 0 0)",
            }
        if bt == BoundaryType.WALL_NO_SLIP:
            return {"type": "noSlip"}
        if bt == BoundaryType.WALL_SLIP:
            return {"type": "slip"}
        if bt == BoundaryType.WALL_MOVING:
            v = self.wall_velocity or (0, 0, 0)
            return {
                "type": "fixedValue",
                "value": f"uniform ({v[0]} {v[1]} {v[2]})",
            }
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.CYCLIC:
            return {"type": "cyclic"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        if bt == BoundaryType.FREESTREAM:
            v = self.velocity or (0, 0, 0)
            return {
                "type": "freestreamVelocity",
                "freestreamValue": f"uniform ({v[0]} {v[1]} {v[2]})",
            }
        return {"type": "zeroGradient"}

    def _pressure_bc(self) -> dict:
        bt = self.boundary_type
        p = self.pressure if self.pressure is not None else 0
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_MASS_FLOW):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.INLET_PRESSURE:
            return {"type": "totalPressure", "p0": f"uniform {p}", "value": f"uniform {p}"}
        if bt == BoundaryType.OUTLET_PRESSURE:
            return {"type": "fixedValue", "value": f"uniform {p}"}
        if bt == BoundaryType.OUTLET_ZERO_GRADIENT:
            return {"type": "zeroGradient"}
        if bt == BoundaryType.OUTLET_INLETOUTLET:
            return {"type": "fixedValue", "value": f"uniform {p}"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.CYCLIC:
            return {"type": "cyclic"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        if bt == BoundaryType.FREESTREAM:
            return {"type": "freestreamPressure", "freestreamValue": f"uniform {p}"}
        return {"type": "zeroGradient"}

    def _temperature_bc(self) -> dict:
        bt = self.boundary_type
        T = self.temperature if self.temperature is not None else 300
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            return {"type": "fixedValue", "value": f"uniform {T}"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT,
                  BoundaryType.OUTLET_INLETOUTLET):
            return {"type": "zeroGradient"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "zeroGradient"}

    def _k_bc(self) -> dict:
        """Turbulent kinetic energy BC."""
        bt = self.boundary_type
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            # Estimate k from turbulence intensity and velocity
            if self.velocity and self.turbulent_intensity:
                U_mag = (sum(v**2 for v in self.velocity)) ** 0.5
                k = 1.5 * (self.turbulent_intensity * max(U_mag, 0.1)) ** 2
            else:
                k = 0.1
            return {"type": "fixedValue", "value": f"uniform {k:.6f}"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.OUTLET_INLETOUTLET:
            return {"type": "inletOutlet", "inletValue": "uniform 0.1", "value": "uniform 0.1"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "kqRWallFunction", "value": "uniform 0"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "zeroGradient"}

    def _omega_bc(self) -> dict:
        """Specific dissipation rate BC (k-omega models)."""
        bt = self.boundary_type
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            if self.turbulent_length_scale and self.turbulent_intensity and self.velocity:
                U_mag = (sum(v**2 for v in self.velocity)) ** 0.5
                k = 1.5 * (self.turbulent_intensity * max(U_mag, 0.1)) ** 2
                omega = k**0.5 / (0.09**0.25 * max(self.turbulent_length_scale, 1e-6))
            else:
                omega = 100
            return {"type": "fixedValue", "value": f"uniform {omega:.2f}"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.OUTLET_INLETOUTLET:
            return {"type": "inletOutlet", "inletValue": "uniform 100", "value": "uniform 100"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "omegaWallFunction", "value": "uniform 100"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "zeroGradient"}

    def _epsilon_bc(self) -> dict:
        """Turbulent dissipation rate BC (k-epsilon models)."""
        bt = self.boundary_type
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            if self.turbulent_length_scale and self.turbulent_intensity and self.velocity:
                U_mag = (sum(v**2 for v in self.velocity)) ** 0.5
                k = 1.5 * (self.turbulent_intensity * max(U_mag, 0.1)) ** 2
                epsilon = 0.09 * k**1.5 / max(self.turbulent_length_scale, 1e-6)
            else:
                epsilon = 10
            return {"type": "fixedValue", "value": f"uniform {epsilon:.4f}"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT):
            return {"type": "zeroGradient"}
        if bt == BoundaryType.OUTLET_INLETOUTLET:
            return {"type": "inletOutlet", "inletValue": "uniform 10", "value": "uniform 10"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "epsilonWallFunction", "value": "uniform 10"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "zeroGradient"}

    def _nut_bc(self) -> dict:
        """Turbulent viscosity BC."""
        bt = self.boundary_type
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            return {"type": "calculated", "value": "uniform 0"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT,
                  BoundaryType.OUTLET_INLETOUTLET):
            return {"type": "calculated", "value": "uniform 0"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING):
            return {"type": "nutkWallFunction", "value": "uniform 0"}
        if bt == BoundaryType.WALL_ROUGH:
            return {
                "type": "nutkRoughWallFunction",
                "Ks": f"uniform {self.roughness_height or 0.001}",
                "Cs": f"uniform {self.roughness_constant or 0.5}",
                "value": "uniform 0",
            }
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "calculated", "value": "uniform 0"}

    def _nutilda_bc(self) -> dict:
        """Spalart-Allmaras turbulence variable BC."""
        bt = self.boundary_type
        if bt in (BoundaryType.INLET_VELOCITY, BoundaryType.INLET_PRESSURE,
                  BoundaryType.INLET_MASS_FLOW):
            return {"type": "fixedValue", "value": "uniform 0"}
        if bt in (BoundaryType.OUTLET_PRESSURE, BoundaryType.OUTLET_ZERO_GRADIENT,
                  BoundaryType.OUTLET_INLETOUTLET):
            return {"type": "zeroGradient"}
        if bt in (BoundaryType.WALL_NO_SLIP, BoundaryType.WALL_SLIP,
                  BoundaryType.WALL_MOVING, BoundaryType.WALL_ROUGH):
            return {"type": "fixedValue", "value": "uniform 0"}
        if bt == BoundaryType.SYMMETRY:
            return {"type": "symmetry"}
        if bt == BoundaryType.EMPTY:
            return {"type": "empty"}
        return {"type": "zeroGradient"}

    def to_dict(self) -> dict:
        """Serialize to dict for JSON/API transport."""
        d = {
            "patch_name": self.patch_name,
            "boundary_type": self.boundary_type.value,
        }
        for attr in ("velocity", "pressure", "temperature", "mass_flow_rate",
                      "turbulent_intensity", "turbulent_length_scale",
                      "wall_velocity", "roughness_height", "roughness_constant"):
            val = getattr(self, attr)
            if val is not None:
                d[attr] = val
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "BoundaryCondition":
        """Deserialize from dict."""
        data = dict(data)
        data["boundary_type"] = BoundaryType(data["boundary_type"])
        return cls(**data)
