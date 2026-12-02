"""Módulo 06 - Execução unificada das métricas finais de risco e Block Bootstrap (1850–2100)."""
import argparse
import importlib
import importlib.util
import logging
import sys
from pathlib import Path
import pandas as pd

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
config_06 = _load_file("mod06_config", CURRENT_DIR / "config.py")
risk_06 = _load_file("mod06_risk", CURRENT_DIR / "risk.py")
plots_06 = _load_file("mod06_plots", CURRENT_DIR / "plots.py")

CASCADE_DIR = config_06.CASCADE_DIR
HAZARDS_DIR = config_06.HAZARDS_DIR
TABLES_DIR = config_06.TABLES_DIR
FIGURES_DIR = config_06.FIGURES_DIR
CONTINUOUS_SCENARIO_NAME = config_06.CONTINUOUS_SCENARIO_NAME
BOOTSTRAP_SAMPLES = config_06.BOOTSTRAP_SAMPLES
BLOCK_SIZE_DAYS = config_06.BLOCK_SIZE_DAYS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 06 - Métricas Unificadas (1850–2100) e Block Bootstrap")
    logger.info("=" * 60)

    for model in config_00.MODELS:
        cascade_file = CASCADE_DIR / f"{model}_cascade_{CONTINUOUS_SCENARIO_NAME}.parquet"
        mc_file = CASCADE_DIR / f"{model}_mc_ou_{CONTINUOUS_SCENARIO_NAME}.parquet"
        hazards_file = HAZARDS_DIR / f"{model}_hazards_{CONTINUOUS_SCENARIO_NAME}.nc"

        if not cascade_file.exists() or not hazards_file.exists():
            logger.warning(f"  [SKIPPED] Arquivos contínuos em falta para {model}.")
            continue

        logger.info("-" * 40)
        logger.info(f"Processando métricas unificadas e Bootstrap (B={args.n_boot}) para {model}...")

        mc_df = pd.read_parquet(mc_file) if mc_file.exists() else None
        hazards = risk_06.load_hazards(hazards_file)
        try:
            cascade_df = risk_06.load_cascade(cascade_file, hazards)
            metrics, annual = risk_06.compute_metrics(
                cascade_df,
                hazards,
                mc_df=mc_df,
                n_boot=args.n_boot,
                block_size=BLOCK_SIZE_DAYS,
            )
        finally:
            hazards.close()

        metrics_file = TABLES_DIR / f"{model}_metrics_{CONTINUOUS_SCENARIO_NAME}.csv"
        annual_file = TABLES_DIR / f"{model}_annual_{CONTINUOUS_SCENARIO_NAME}.csv"

        pd.DataFrame([metrics]).to_csv(metrics_file, index=False)
        annual.to_csv(annual_file)
        logger.info(f"  [SUCESSO] Tabelas unificadas salvas: {metrics_file.name} | {annual_file.name}")
        logger.info(
            f"            > LEA = {metrics['LEA']:.4f} (IC 95%: [{metrics['LEA_CI95_low']:.4f}, {metrics['LEA_CI95_high']:.4f}])"
        )
        logger.info(
            f"            > IHSH = {metrics['IHSH']:.3f} (IC 95%: [{metrics['IHSH_CI95_low']:.3f}, {metrics['IHSH_CI95_high']:.3f}])"
        )

        plot_dir = FIGURES_DIR / f"{model}_{CONTINUOUS_SCENARIO_NAME}"
        plots_06.plot_all(annual, metrics, plot_dir)
        logger.info(f"  [SUCESSO] Figuras finais salvas em: {plot_dir}")

    logger.info("=" * 60)
    logger.info("Módulo 06 concluído com sucesso. Pipeline contínuo finalizado!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Módulo de Risco Contínuo e Block Bootstrap")
    parser.add_argument("--verbose", action="store_true", help="Ativa log detalhado")
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_SAMPLES, help="Amostras Bootstrap")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)