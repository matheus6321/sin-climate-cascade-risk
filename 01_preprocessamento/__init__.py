"""Módulo 01: Pré-processamento, padronização, recorte espacial e unificação contínua (1850–2100)."""

from .config import CONTINUOUS_SCENARIO_NAME, DATA_DIR, DOMAIN_BBOX, PROCESSED_DIR, PROJECT_ROOT
from .preprocess import (
    build_continuous_series,
    convert_units,
    crop_spatial_domain,
    drop_extra_coords,
    fix_calendar,
    normalize_longitude,
    preprocess_single,
)

__all__ = [
    "CONTINUOUS_SCENARIO_NAME",
    "DATA_DIR",
    "DOMAIN_BBOX",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "build_continuous_series",
    "convert_units",
    "crop_spatial_domain",
    "drop_extra_coords",
    "fix_calendar",
    "normalize_longitude",
    "preprocess_single",
]