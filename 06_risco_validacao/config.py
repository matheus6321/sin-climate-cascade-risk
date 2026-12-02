"""Módulo 06 - Configuração das métricas contínuas, Block Bootstrap e relatórios."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

CASCADE_DIR = DATA_DIR / "processed" / "cascade"
HAZARDS_DIR = DATA_DIR / "processed" / "hazards"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"
BOOTSTRAP_SAMPLES = 1000
BLOCK_SIZE_DAYS = 30