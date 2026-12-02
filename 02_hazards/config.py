"""Módulo 02 - Configuração dos limiares climatológicos (ETCCDI) e série contínua."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_CMIP6_DIR = DATA_DIR / "processed" / "cmip6"
HAZARDS_DIR = DATA_DIR / "processed" / "hazards"

HAZARDS_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"

# Período climatológico padrão de referência (WMO / ETCCDI)
BASELINE_START = "1961-01-01"
BASELINE_END = "1990-12-31"

# Janela móvel centrada de 15 dias (+/- 7 dias) para suavização estatística dos percentis
CLIMATOLOGY_WINDOW_DAYS = 15

# Limiares de extremos
HEATWAVE_PCT = 90
HEAVY_PRECIP_PCT = 95
HEATWAVE_MIN_DAYS = 3