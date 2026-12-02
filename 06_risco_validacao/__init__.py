"""Módulo 06: Métricas finais contínuas (1850–2100), Block Bootstrap e validação."""

from .config import (
    BOOTSTRAP_SAMPLES,
    CASCADE_DIR,
    CONTINUOUS_SCENARIO_NAME,
    DATA_DIR,
    FIGURES_DIR,
    HAZARDS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
)
from .plots import plot_all
from .risk import annual_aggregation, block_bootstrap_ci, compute_metrics, load_cascade, load_hazards

__all__ = [
    "BOOTSTRAP_SAMPLES",
    "CASCADE_DIR",
    "CONTINUOUS_SCENARIO_NAME",
    "DATA_DIR",
    "FIGURES_DIR",
    "HAZARDS_DIR",
    "OUTPUTS_DIR",
    "PROJECT_ROOT",
    "TABLES_DIR",
    "plot_all",
    "annual_aggregation",
    "block_bootstrap_ci",
    "compute_metrics",
    "load_cascade",
    "load_hazards",
]