"""Módulo 03: Modelagem estocástica via Processos de Ornstein-Uhlenbeck (OU) sobre série contínua."""

from .config import (
    CONTINUOUS_SCENARIO_NAME,
    DATA_DIR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_CMIP6_DIR,
    PROJECT_ROOT,
    STOCHASTIC_DIR,
)
from .ou_copulas import estimate_deterministic, fit_ou_grid, fit_ou_vectorized

__all__ = [
    "CONTINUOUS_SCENARIO_NAME",
    "DATA_DIR",
    "FIGURES_DIR",
    "OUTPUTS_DIR",
    "PROCESSED_CMIP6_DIR",
    "PROJECT_ROOT",
    "STOCHASTIC_DIR",
    "estimate_deterministic",
    "fit_ou_grid",
    "fit_ou_vectorized",
]