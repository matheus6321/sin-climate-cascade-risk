"""Módulo 03 - Execução da calibração do Processo de Ornstein-Uhlenbeck (1850–2100)."""
import argparse
import importlib
import importlib.util
import logging
import sys
import warnings
from pathlib import Path
import numpy as np
import xarray as xr

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


config_00 = importlib.import_module("00_config_dados.config")
config_03 = _load_file("mod03_config", CURRENT_DIR / "config.py")
ou_03 = _load_file("mod03_ou", CURRENT_DIR / "ou_copulas.py")

PROCESSED_CMIP6_DIR = config_03.PROCESSED_CMIP6_DIR
STOCHASTIC_DIR = config_03.STOCHASTIC_DIR
CONTINUOUS_SCENARIO_NAME = config_03.CONTINUOUS_SCENARIO_NAME
fit_ou_grid = ou_03.fit_ou_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 03 - Calibração Contínua do Processo Ornstein-Uhlenbeck")
    logger.info("=" * 60)

    for model in config_00.MODELS:
        tas_file = PROCESSED_CMIP6_DIR / f"{model}_tas_{CONTINUOUS_SCENARIO_NAME}.nc"
        out_file = STOCHASTIC_DIR / f"{model}_ou_params_{CONTINUOUS_SCENARIO_NAME}.nc"

        if not tas_file.exists():
            logger.error(f"  [FALHA] Ficheiro {tas_file.name} não encontrado. Rode o Módulo 01.")
            continue

        if out_file.exists() and not args.force:
            logger.info(f"  [SKIPPED] Parâmetros OU já calibrados: {out_file.name} (use --force).")
            continue

        logger.info("-" * 40)
        logger.info(f"Ajustando modelo OU contínuo (1850–2100) para {model}...")

        with xr.open_dataset(tas_file) as ds:
            tas = ds["tas"].compute()

        ou_params = fit_ou_grid(tas)
        ou_params.to_netcdf(out_file)

        logger.info(f"  [SUCESSO] Matrizes estocásticas salvas: {out_file.name}")

        k = ou_params["kappa"].values
        tau = ou_params["tau"].values
        s = ou_params["sigma"].values

        logger.info(f"            > kappa: média={np.nanmean(k):.4f} 1/dia (tau médio={np.nanmean(tau):.2f} dias)")
        logger.info(f"            > sigma: média={np.nanmean(s):.4f} °C/sqrt(dia)")

    logger.info("=" * 60)
    logger.info("Módulo 03 concluído com sucesso.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibração espacial contínua do Processo OU")
    parser.add_argument("--verbose", action="store_true", help="Ativa log de debug")
    parser.add_argument("--force", action="store_true", help="Força recalibração")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)