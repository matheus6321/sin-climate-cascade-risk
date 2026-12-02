"""Módulo 05: Cascata de falhas contínua (1850–2100), Monte Carlo OU e animação da rede."""

from .cascade import (
    apply_manual_capacity,
    load_network,
    simulate_cascade,
    simulate_cascade_detailed,
    simulate_monte_carlo_ou,
)
from .config import (
    CASCADE_DIR,
    CONTINUOUS_SCENARIO_NAME,
    DATA_DIR,
    FIGURES_DIR,
    MC_REALIZATIONS,
    OUTPUTS_DIR,
    PROCESSED_STOCHASTIC_DIR,
    PROCESSED_STRESS_DIR,
    PROJECT_ROOT,
    VIDEOS_DIR,
)
from .sweep import run_sweep
from .sweep_plots import plot_heatmaps, plot_sensitivity, plot_transition_curve

__all__ = [
    "CASCADE_DIR",
    "CONTINUOUS_SCENARIO_NAME",
    "DATA_DIR",
    "FIGURES_DIR",
    "MC_REALIZATIONS",
    "OUTPUTS_DIR",
    "PROCESSED_STOCHASTIC_DIR",
    "PROCESSED_STRESS_DIR",
    "PROJECT_ROOT",
    "VIDEOS_DIR",
    "apply_manual_capacity",
    "load_network",
    "simulate_cascade",
    "simulate_cascade_detailed",
    "simulate_monte_carlo_ou",
    "run_sweep",
    "plot_heatmaps",
    "plot_sensitivity",
    "plot_transition_curve",
]