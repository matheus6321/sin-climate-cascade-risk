"""Módulo 04: Acoplamento espacial contínuo de estresse multivariado na rede do SIN."""

from .config import (
    CONTINUOUS_SCENARIO_NAME,
    DADOS_REAIS_DIR,
    DATA_DIR,
    PROCESSED_HAZARDS_DIR,
    PROJECT_ROOT,
    STRESS_DIR,
    WEIGHT_HP,
    WEIGHT_HW,
)
from .stress import compute_stress, load_real_network, save_network

__all__ = [
    "CONTINUOUS_SCENARIO_NAME",
    "DADOS_REAIS_DIR",
    "DATA_DIR",
    "PROCESSED_HAZARDS_DIR",
    "PROJECT_ROOT",
    "STRESS_DIR",
    "WEIGHT_HP",
    "WEIGHT_HW",
    "compute_stress",
    "load_real_network",
    "save_network",
]