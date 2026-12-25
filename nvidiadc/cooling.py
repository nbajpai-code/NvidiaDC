"""DGX / GB200 direct-to-chip liquid-cooling thermal & CDU flow-rate calculator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

# Specific heat capacity (J/(kg*K)) and density (kg/L) of PG25 water-glycol coolant
_PG25_CP_J_KG_K = 3900.0
_PG25_DENSITY_KG_L = 1.025


@dataclass(frozen=True)
class LiquidCoolingPlan:
    """Rack-level liquid-cooling thermal & facility power engineering estimate."""

    rack_it_kw: float
    liquid_capture_fraction: float
    liquid_heat_kw: float
    air_heat_kw: float
    delta_t_c: float
    required_cdu_flow_lpm: float
    facility_total_kw: float
    effective_pue: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def calculate_rack_cooling(
    rack_it_kw: float,
    liquid_capture_fraction: float = 0.85,
    delta_t_c: float = 10.0,
    pue: float = 1.12,
) -> LiquidCoolingPlan:
    """Compute CDU flow rate (LPM) and heat rejection split for an AI Factory rack.

    Uses Q = m_dot * c_p * delta_T with PG25 coolant.
    """
    if rack_it_kw <= 0:
        raise ValueError("rack_it_kw must be positive.")
    if not (0.0 <= liquid_capture_fraction <= 1.0):
        raise ValueError("liquid_capture_fraction must be in [0.0, 1.0].")
    if delta_t_c <= 0:
        raise ValueError("delta_t_c must be positive.")
    if pue < 1.0:
        raise ValueError("pue must be >= 1.0.")

    liquid_kw = rack_it_kw * liquid_capture_fraction
    air_kw = rack_it_kw - liquid_kw
    # Q (W) = (L/s) * density * cp * deltaT  -> LPM = 60 * Q / (density * cp * deltaT)
    flow_lpm = (60.0 * (liquid_kw * 1000.0)) / (_PG25_DENSITY_KG_L * _PG25_CP_J_KG_K * delta_t_c)
    facility_kw = rack_it_kw * pue

    return LiquidCoolingPlan(
        rack_it_kw=round(rack_it_kw, 2),
        liquid_capture_fraction=round(liquid_capture_fraction, 3),
        liquid_heat_kw=round(liquid_kw, 2),
        air_heat_kw=round(air_kw, 2),
        delta_t_c=round(delta_t_c, 2),
        required_cdu_flow_lpm=round(flow_lpm, 2),
        facility_total_kw=round(facility_kw, 2),
        effective_pue=round(pue, 3),
    )
