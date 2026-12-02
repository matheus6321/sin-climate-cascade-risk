"""Módulo 03 - Configuração da modelagem estocástica de Ornstein-Uhlenbeck."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_CMIP6_DIR = DATA_DIR / "processed" / "cmip6"
STOCHASTIC_DIR = DATA_DIR / "processed" / "stochastic"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

STOCHASTIC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"