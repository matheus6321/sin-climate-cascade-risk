"""Módulo 02: Extração estatística de eventos extremos (janela ETCCDI 15 dias) sobre série contínua."""

from .config import (
    BASELINE_END,
    BASELINE_START,
    CLIMATOLOGY_WINDOW_DAYS,
    CONTINUOUS_SCENARIO_NAME,
    DATA_DIR,
    HAZARDS_DIR,
    HEATWAVE_MIN_DAYS,
    HEATWAVE_PCT,
    HEAVY_PRECIP_PCT,
    PROCESSED_CMIP6_DIR,
    PROJECT_ROOT,
)
from .hazards import (
    build_hazard_catalog,
    identify_heatwaves,
    identify_heavy_precip,
    percentile_threshold,
)

__all__ = [
    "BASELINE_END",
    "BASELINE_START",
    "CLIMATOLOGY_WINDOW_DAYS",
    "CONTINUOUS_SCENARIO_NAME",
    "DATA_DIR",
    "HAZARDS_DIR",
    "HEATWAVE_MIN_DAYS",
    "HEATWAVE_PCT",
    "HEAVY_PRECIP_PCT",
    "PROCESSED_CMIP6_DIR",
    "PROJECT_ROOT",
    "build_hazard_catalog",
    "identify_heatwaves",
    "identify_heavy_precip",
    "percentile_threshold",
]