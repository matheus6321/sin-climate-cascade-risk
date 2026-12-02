"""Módulo 02 - Execução da extração de eventos extremos na série contínua (2000–2100)."""
import argparse
import importlib
import importlib.util
import logging
import sys
import warnings
from pathlib import Path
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
config_02 = _load_file("mod02_config", CURRENT_DIR / "config.py")
hazards_02 = _load_file("mod02_hazards", CURRENT_DIR / "hazards.py")

PROCESSED_CMIP6_DIR = config_02.PROCESSED_CMIP6_DIR
HAZARDS_DIR = config_02.HAZARDS_DIR
CONTINUOUS_SCENARIO_NAME = config_02.CONTINUOUS_SCENARIO_NAME
build_hazard_catalog = hazards_02.build_hazard_catalog

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 02 - Processamento Multi-Hazard Contínuo (2000–2100)")
    logger.info("=" * 60)

    for model in config_00.MODELS:
        tas_cont_file = PROCESSED_CMIP6_DIR / f"{model}_tas_{CONTINUOUS_SCENARIO_NAME}.nc"
        pr_cont_file = PROCESSED_CMIP6_DIR / f"{model}_pr_{CONTINUOUS_SCENARIO_NAME}.nc"
        tas_hist_file = PROCESSED_CMIP6_DIR / f"{model}_tas_historical.nc"
        pr_hist_file = PROCESSED_CMIP6_DIR / f"{model}_pr_historical.nc"
        out_file = HAZARDS_DIR / f"{model}_hazards_{CONTINUOUS_SCENARIO_NAME}.nc"

        if not all(p.exists() for p in [tas_cont_file, pr_cont_file, tas_hist_file, pr_hist_file]):
            logger.error(f"[ERRO FATAL] Arquivos CMIP6 ausentes para {model}. Rode o Módulo 01 primeiro.")
            continue

        if out_file.exists() and not args.force:
            logger.info(f"  [SKIPPED] Hazards contínuos já mapeados: {out_file.name} (use --force).")
            continue

        logger.info(f"Mapeando hazards 2000–2100 para {model} (baseline WMO 1961–1990)...")
        with xr.open_dataset(tas_cont_file, chunks={"time": -1, "lat": 20, "lon": 20}) as ds_tas, \
             xr.open_dataset(pr_cont_file, chunks={"time": -1, "lat": 20, "lon": 20}) as ds_pr, \
             xr.open_dataset(tas_hist_file, chunks={"time": -1, "lat": 20, "lon": 20}) as ds_tas_h, \
             xr.open_dataset(pr_hist_file, chunks={"time": -1, "lat": 20, "lon": 20}) as ds_pr_h:

            catalog = build_hazard_catalog(
                ds_tas["tas"],
                ds_pr["pr"],
                tas_hist=ds_tas_h["tas"],
                pr_hist=ds_pr_h["pr"],
            )
            catalog.attrs["transition_date"] = ds_tas.attrs.get("transition_date", "2015-01-01")

            catalog = catalog.chunk({"time": -1, "lat": 10, "lon": 10})
            catalog.to_netcdf(out_file)

            logger.info(f"  [SUCESSO] Matriz contínua salva: {out_file.name}")
            n_hw = int(catalog["heatwave"].sum().compute())
            n_hp = int(catalog["heavy_precip"].sum().compute())
            logger.info(f"            > Dias totais de Heatwave (2000–2100): {n_hw}")
            logger.info(f"            > Dias totais de Heavy Precip (2000–2100): {n_hp}")

    logger.info("=" * 60)
    logger.info("Módulo 02 concluído com sucesso.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extração de Hazards Climáticos Contínuos (2000–2100)")
    parser.add_argument("--verbose", action="store_true", help="Ativa log detalhado")
    parser.add_argument("--force", action="store_true", help="Força reescrita dos catálogos")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)