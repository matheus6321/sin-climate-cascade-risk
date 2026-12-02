"""Módulo 00: Configuração global, carregamento de dados CMIP6 e topologia do SIN."""

from .cmip6_loader import find_files, inspect_available, load_cmip6
from .config import (
    CMIP6_ROOT,
    DADOS_REAIS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    INTERIM_DIR,
    MODELS,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    SCENARIOS,
    VARIABLES,
)
from .rede import gerar_rede_sin

__all__ = [
    "CMIP6_ROOT",
    "DADOS_REAIS_DIR",
    "DATA_DIR",
    "FIGURES_DIR",
    "INTERIM_DIR",
    "MODELS",
    "OUTPUTS_DIR",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "RAW_DIR",
    "SCENARIOS",
    "VARIABLES",
    "find_files",
    "inspect_available",
    "load_cmip6",
    "gerar_rede_sin",
]