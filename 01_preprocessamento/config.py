"""Módulo 01 - Configuração do pré-processamento georreferenciado e série contínua (2000–2100)."""
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "cmip6"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_SCENARIO_NAME = "continuous"
CONTINUOUS_START_DATE = "2000-01-01"
CONTINUOUS_END_DATE = "2100-12-31"
TRANSITION_DATE = "2015-01-01"

DOMAIN_BBOX = {
    "lat_min": -35.0,
    "lat_max": 6.0,
    "lon_min": -76.0,
    "lon_max": -32.0,
}