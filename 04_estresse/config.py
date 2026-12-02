"""Módulo 04 - Configuração do acoplamento contínuo de estresse climático na rede."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

DADOS_REAIS_DIR = PROJECT_ROOT / "dados_reais"
PROCESSED_HAZARDS_DIR = DATA_DIR / "processed" / "hazards"
STRESS_DIR = DATA_DIR / "processed" / "stress"

STRESS_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"

# Pesos físicos do modelo: S_i(t) = w_HW * HW_i(t) + w_HP * HP_i(t)
WEIGHT_HW = 1.0
WEIGHT_HP = 0.5