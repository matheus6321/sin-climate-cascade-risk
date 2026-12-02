"""Módulo 00 - Execução: inspeciona dados CMIP6 e gera topologia de rede."""
import argparse
import logging
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from cmip6_loader import inspect_available, load_cmip6
from config import CMIP6_ROOT, MODELS, SCENARIOS, VARIABLES
from rede import gerar_rede_sin

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 00 - Configuração e Dados CMIP6")
    logger.info("=" * 60)
    logger.info(f"CMIP6_ROOT: {CMIP6_ROOT}")
    logger.info(f"Modelos: {MODELS}")
    logger.info(f"Cenários: {SCENARIOS}")
    logger.info(f"Variáveis: {VARIABLES}")

    # 1. Inspecionar o que existe no CMIP6
    available = inspect_available()

    if not available:
        logger.warning(
            "Nenhum arquivo CMIP6 encontrado. Defina a variável de ambiente CMIP6_ROOT "
            "ou coloque os arquivos .nc em data/raw/."
        )
    elif args.test:
        key = next(iter(available))
        model, var, scen = key.split("/")
        logger.info(f"Testando abertura de: {key}")
        ds = load_cmip6(model, var, scen)
        logger.info(f"Shape: {dict(ds.sizes)}")
        logger.info(f"Variáveis: {list(ds.data_vars)}")
        logger.info(f"Coords: {list(ds.coords)}")
        ds.close()

    # 2. Gerar a Rede do Sistema Interligado Nacional (Física do Modelo)
    if args.gerar_rede:
        logger.info("-" * 60)
        logger.info("Construindo e exportando a malha do SIN...")
        gerar_rede_sin()

    logger.info("Módulo 00 concluído.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Módulo 00 - Configuração e Topologia do SIN")
    parser.add_argument("--verbose", action="store_true", help="Ativa logs detalhados (DEBUG)")
    parser.add_argument("--test", action="store_true", help="Abre um arquivo de exemplo do CMIP6")
    parser.add_argument(
        "--sem-rede",
        action="store_false",
        dest="gerar_rede",
        help="Pula a etapa de geração da rede elétrica do SIN",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)