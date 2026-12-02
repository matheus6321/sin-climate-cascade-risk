"""Módulo 05 - Execução contínua da cascata calibrada para o SIN e Monte Carlo OU (2000–2100)."""
import argparse
import importlib
import importlib.util
import logging
import sys
from pathlib import Path
import pandas as pd
import xarray as xr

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
config_05 = _load_file("mod05_config", CURRENT_DIR / "config.py")
cascade_05 = _load_file("mod05_cascade", CURRENT_DIR / "cascade.py")
sweep_05 = _load_file("mod05_sweep", CURRENT_DIR / "sweep.py")
plots_05 = _load_file("mod05_sweep_plots", CURRENT_DIR / "sweep_plots.py")

PROCESSED_STRESS_DIR = config_05.PROCESSED_STRESS_DIR
PROCESSED_STOCHASTIC_DIR = config_05.PROCESSED_STOCHASTIC_DIR
CASCADE_DIR = config_05.CASCADE_DIR
FIGURES_DIR = config_05.FIGURES_DIR
CONTINUOUS_SCENARIO_NAME = config_05.CONTINUOUS_SCENARIO_NAME
MC_REALIZATIONS = config_05.MC_REALIZATIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("=" * 60)
    logger.info("Módulo 05 - Simulação Contínua Calibrada do SIN (2000–2100)")
    logger.info("=" * 60)

    for model in config_00.MODELS:
        network_file = PROCESSED_STRESS_DIR / f"{model}_network.graphml"
        stress_file = PROCESSED_STRESS_DIR / f"{model}_stress_{CONTINUOUS_SCENARIO_NAME}.parquet"
        ou_file = PROCESSED_STOCHASTIC_DIR / f"{model}_ou_params_{CONTINUOUS_SCENARIO_NAME}.nc"

        if not network_file.exists() or not stress_file.exists():
            logger.error(f"  [FALHA] Arquivos contínuos ausentes para {model}. Rode o Módulo 04.")
            continue

        G = cascade_05.load_network(network_file)
        cascade_05.apply_manual_capacity(G)
        stress_df = pd.read_parquet(stress_file)

        alpha_op = args.alpha
        scale_op = args.scale
        decay_op = args.decay

        # 1. Simulação Contínua Determinística (2000-2100)
        cascade_out = CASCADE_DIR / f"{model}_cascade_{CONTINUOUS_SCENARIO_NAME}.parquet"
        if not cascade_out.exists() or args.force:
            logger.info(
                f"  -> Rodando simulação contínua (2000–2100, alpha={alpha_op}, scale={scale_op}, decay={decay_op})..."
            )
            result = cascade_05.simulate_cascade(
                stress_df, G, alpha=alpha_op, scale=scale_op, decay=decay_op
            )
            result.to_parquet(cascade_out)
            logger.info(f"  [SUCESSO] Cascata contínua salva: {cascade_out.name}")
        else:
            logger.info(f"  [SKIPPED] Cascata contínua já calculada: {cascade_out.name}")

        # 2. Ensemble de Monte Carlo acoplado ao Processo OU
        mc_out = CASCADE_DIR / f"{model}_mc_ou_{CONTINUOUS_SCENARIO_NAME}.parquet"
        if (not mc_out.exists() or args.force) and ou_file.exists():
            with xr.open_dataset(ou_file) as ou_ds:
                mc_df = cascade_05.simulate_monte_carlo_ou(
                    stress_df,
                    G,
                    ou_ds,
                    n_realizations=args.mc_runs,
                    alpha=alpha_op,
                    scale=scale_op,
                    decay=decay_op,
                )
            mc_df.to_parquet(mc_out)
            logger.info(f"  [SUCESSO] Ensemble Monte Carlo OU salvo: {mc_out.name}")
        elif not ou_file.exists():
            logger.warning(f"  [AVISO] Parâmetros OU não encontrados em {ou_file.name}; pulando Monte Carlo.")

        # 3. Grid Search & Superfície de Resposta Contínua
        sweep_out = CASCADE_DIR / f"{model}_sweep_results_{CONTINUOUS_SCENARIO_NAME}.csv"
        if not sweep_out.exists() or args.force:
            logger.info("  -> Resolvendo Grid Search contínuo (Borda do Caos)...")
            sweep_df = sweep_05.run_sweep(
                stress_df,
                G,
                simulate_fn=cascade_05.simulate_cascade,
                sample_days=min(len(stress_df), 4000),
            )
            sweep_df.to_csv(sweep_out, index=False)
            logger.info(f"  [SUCESSO] Superfície de resposta salva: {sweep_out.name}")
        else:
            logger.info(f"  [SKIPPED] Sweep contínuo já calculado: {sweep_out.name}")
            sweep_df = pd.read_csv(sweep_out)

        # 4. Gráficos da Transição de Fase Unificada
        plot_dir = FIGURES_DIR / f"{model}_{CONTINUOUS_SCENARIO_NAME}"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plots_05.plot_heatmaps(sweep_df, plot_dir)
        plots_05.plot_transition_curve(sweep_df, plot_dir)
        plots_05.plot_sensitivity(sweep_df, plot_dir)
        logger.info(f"  [SUCESSO] Figuras de transição de fase salvas em '{plot_dir}'")

    logger.info("=" * 60)
    logger.info("Módulo 05 concluído com sucesso.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulação Contínua de Transição de Fase no SIN")
    parser.add_argument("--verbose", action="store_true", help="Ativa log detalhado")
    parser.add_argument("--force", action="store_true", help="Força re-execução")
    parser.add_argument("--alpha", type=float, default=0.25, help="Fator de redistribuição Motter-Lai pós-ERAC")
    parser.add_argument("--scale", type=float, default=52.0, help="Escala física de estresse climático (MW)")
    parser.add_argument("--decay", type=float, default=0.60, help="Retenção temporal de sobrecarga")
    parser.add_argument("--mc-runs", type=int, default=MC_REALIZATIONS, help="Realizações Monte Carlo OU")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    main(cli_args)