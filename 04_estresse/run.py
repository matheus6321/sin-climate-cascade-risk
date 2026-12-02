"""Módulo 04 - Execução do acoplamento contínuo de estresse na rede do SIN (1850–2100)."""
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
config_04 = _load_file("mod04_config", CURRENT_DIR / "config.py")
stress_04 = _load_file("mod04_stress", CURRENT_DIR / "stress.py")

PROCESSED_HAZARDS_DIR = config_04.PROCESSED_HAZARDS_DIR
STRESS_DIR = config_04.STRESS_DIR
DADOS_REAIS_DIR = config_04.DADOS_REAIS_DIR
CONTINUOUS_SCENARIO_NAME = config_04.CONTINUOUS_SCENARIO_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 04 - Acoplamento Contínuo de Estresse no SIN (1850–2100)")
    logger.info("=" * 60)

    nodes_path = DADOS_REAIS_DIR / "nos.csv"
    edges_path = DADOS_REAIS_DIR / "arestas.csv"

    if not nodes_path.exists() or not edges_path.exists():
        logger.error(f"[ERRO FATAL] Topologia da rede não encontrada em {DADOS_REAIS_DIR}. Rode o Módulo 00.")
        return

    for model in config_00.MODELS:
        hazard_file = PROCESSED_HAZARDS_DIR / f"{model}_hazards_{CONTINUOUS_SCENARIO_NAME}.nc"
        stress_file = STRESS_DIR / f"{model}_stress_{CONTINUOUS_SCENARIO_NAME}.parquet"

        if not hazard_file.exists():
            logger.error(f"  [FALHA] Matriz contínua {hazard_file.name} não encontrada. Rode o Módulo 02.")
            continue

        if stress_file.exists() and not args.force:
            logger.info(f"  [SKIPPED] Estresse contínuo já mapeado: {stress_file.name} (use --force).")
            continue

        logger.info("-" * 40)
        logger.info(f"Processando estresse físico contínuo (S_i) para {model}...")

        with xr.open_dataset(hazard_file, chunks={"time": -1, "lat": 20, "lon": 20}) as hazards:
            logger.info("  -> Ancorando nós (Usinas/Subestações) na grelha do CMIP6...")
            G = stress_04.load_real_network(nodes_path, edges_path, hazards)

            net_file = STRESS_DIR / f"{model}_network.graphml"
            stress_04.save_network(G, net_file)
            logger.info(f"  [SUCESSO] Grafo referenciado exportado: {G.number_of_nodes()} nós.")

            logger.info("  -> Compilando matriz espaço-temporal contínua de estresse...")
            stress_df = stress_04.compute_stress(hazards, G)
            stress_df.to_parquet(stress_file)

            logger.info(f"  [SUCESSO] Salvo: {stress_file.name}")
            logger.info(f"            > Shape: {stress_df.shape} dias/nós")
            logger.info(f"            > Estresse Médio: {stress_df.values.mean():.4f}")
            logger.info(f"            > Estresse Máximo (Pico): {stress_df.values.max():.2f}")

    logger.info("=" * 60)
    logger.info("Módulo 04 concluído com sucesso.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Acoplamento Contínuo de Estresse na Rede")
    parser.add_argument("--verbose", action="store_true", help="Modo debug")
    parser.add_argument("--force", action="store_true", help="Força reescrita do parquet")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)