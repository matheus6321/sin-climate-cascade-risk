"""Módulo 00 - Configuração global de caminhos, modelos e cenários."""
import os
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
DADOS_REAIS_DIR = PROJECT_ROOT / "dados_reais"

# Cria automaticamente os diretórios essenciais para evitar erros de I/O na execução
for directory in [
    DATA_DIR,
    RAW_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    OUTPUTS_DIR,
    FIGURES_DIR,
    DADOS_REAIS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Permite configurar via variável de ambiente CMIP6_ROOT ou usa data/raw por padrão
_env_cmip6 = os.getenv("CMIP6_ROOT")
CMIP6_ROOT = Path(_env_cmip6) if _env_cmip6 else RAW_DIR

MODELS = ["CanESM5"]
SCENARIOS = ["historical", "ssp585"]
VARIABLES = ["tas", "pr"]