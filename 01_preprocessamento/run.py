"""Módulo 01 - Execução do pré-processamento e unificação contínua (1850–2100)."""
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
loader_00 = importlib.import_module("00_config_dados.cmip6_loader")
config_01 = _load_file("mod01_config", CURRENT_DIR / "config.py")
preprocess_01 = _load_file("mod01_preprocess", CURRENT_DIR / "preprocess.py")

PROCESSED_DIR = config_01.PROCESSED_DIR
CONTINUOUS_SCENARIO_NAME = config_01.CONTINUOUS_SCENARIO_NAME
preprocess_single = preprocess_01.preprocess_single
build_continuous_series = preprocess_01.build_continuous_series

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def process_dataset(model: str, variable: str, scenario: str, force: bool) -> Path | None:
    """Processa e salva um cenário individual caso ainda não exista em disco."""
    out_file = PROCESSED_DIR / f"{model}_{variable}_{scenario}.nc"

    if out_file.exists() and not force:
        logger.info(f"  [SKIPPED] Cenário individual já processado: {out_file.name}")
        return out_file

    logger.info(f"  [PROCESSANDO] {model} | {variable} | {scenario}")
    ds = None
    try:
        ds = loader_00.load_cmip6(model, variable, scenario)
        ds = preprocess_single(ds, variable)
        ds = ds.sortby("time")
        ds = ds.chunk({"time": -1, "lat": 10, "lon": 10})
        ds.to_netcdf(out_file)
        logger.info(f"  [SUCESSO] Salvo: {out_file.name}")
        return out_file
    except FileNotFoundError as e:
        logger.error(f"  [ERRO] Arquivos não encontrados para {model}/{variable}/{scenario}: {e}")
        return None
    except Exception as e:
        logger.error(f"  [FALHA FATAL] Erro ao processar {model}/{variable}/{scenario}: {e}")
        return None
    finally:
        if ds is not None:
            ds.close()


def unify_scenarios(model: str, variable: str, scenario_files: dict[str, Path], force: bool) -> None:
    """Gera o arquivo NetCDF contínuo unificado (1850–2100) a partir dos cenários processados."""
    cont_file = PROCESSED_DIR / f"{model}_{variable}_{CONTINUOUS_SCENARIO_NAME}.nc"

    if cont_file.exists() and not force:
        logger.info(f"  [SKIPPED] Série contínua já existente: {cont_file.name}")
        return

    if len(scenario_files) < 2:
        logger.warning(
            f"  [AVISO] Menos de 2 cenários disponíveis para {model}/{variable}. "
            "Criando série contínua com os cenários encontrados."
        )

    logger.info(f"  [UNIFICANDO] Concatenando série contínua 1850–2100 para {model}/{variable}...")
    opened = {}
    ds_cont = None
    try:
        for scen, fpath in scenario_files.items():
            opened[scen] = xr.open_dataset(fpath, chunks={"time": -1, "lat": 10, "lon": 10})

        ds_cont = build_continuous_series(opened, variable)
        ds_cont = ds_cont.chunk({"time": -1, "lat": 10, "lon": 10})
        ds_cont.to_netcdf(cont_file)

        t0 = str(ds_cont.time.values[0])[:10]
        t1 = str(ds_cont.time.values[-1])[:10]
        logger.info(f"  [SUCESSO] Série contínua salva: {cont_file.name} ({t0} até {t1})")
    except Exception as e:
        logger.error(f"  [FALHA FATAL] Erro na unificação contínua de {model}/{variable}: {e}")
    finally:
        if ds_cont is not None:
            ds_cont.close()
        for ds_item in opened.values():
            ds_item.close()


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 01 - Pré-processamento e Unificação Contínua (1850–2100)")
    logger.info("=" * 60)

    for model in config_00.MODELS:
        for variable in config_00.VARIABLES:
            processed_files = {}
            for scenario in config_00.SCENARIOS:
                out_path = process_dataset(model, variable, scenario, args.force)
                if out_path is not None and out_path.exists():
                    processed_files[scenario] = out_path

            if processed_files:
                unify_scenarios(model, variable, processed_files, args.force)

    logger.info("=" * 60)
    logger.info("Módulo 01 concluído com sucesso.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pré-processamento e fusão contínua CMIP6")
    parser.add_argument("--verbose", action="store_true", help="Ativa log detalhado")
    parser.add_argument("--force", action="store_true", help="Força reprocessamento completo")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)