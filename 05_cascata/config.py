"""Módulo 05 - Configuração da simulação contínua de cascatas, Monte Carlo OU e animação."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_STRESS_DIR = DATA_DIR / "processed" / "stress"
PROCESSED_STOCHASTIC_DIR = DATA_DIR / "processed" / "stochastic"
CASCADE_DIR = DATA_DIR / "processed" / "cascade"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
VIDEOS_DIR = OUTPUTS_DIR / "videos"

CASCADE_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"
TRANSITION_DATE = "2015-01-01"

# Número de realizações estocásticas de Monte Carlo acopladas aos parâmetros OU
MC_REALIZATIONS = 200