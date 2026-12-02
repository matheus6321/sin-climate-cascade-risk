"""Módulo 03 - Plot da componente determinística m(t) e simulação OU."""
import importlib
import importlib.util
import logging
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
config_03 = _load_file("mod03_config", CURRENT_DIR / "config.py")

PROCESSED_CMIP6_DIR = config_03.PROCESSED_CMIP6_DIR
FIGURES_DIR = config_03.FIGURES_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def estimate_seasonality_only(tas: xr.DataArray) -> xr.DataArray:
    """Estima m(t) = a + b1*sin + c1*cos para janela curta (1 ano)."""
    doy = tas.time.dt.dayofyear
    t2pi = 2.0 * np.pi * doy / 365.25

    A = np.vstack([
        np.ones(len(tas.time)),
        np.sin(t2pi).values,
        np.cos(t2pi).values,
    ]).T

    y = tas.values.reshape(len(tas.time), -1)
    valid = ~np.isnan(y).any(axis=1)

    coefs, _, _, _ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
    m_flat = A @ coefs

    return xr.DataArray(m_flat.reshape(tas.shape), coords=tas.coords, dims=tas.dims)


def simulate_ou_pure(kappa: float, sigma: float, n_days: int, seed: int = 42) -> np.ndarray:
    """Simula trajetória estocástica OU via Euler-Maruyama (mu=0)."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n_days)
    dt = 1.0
    dW = rng.normal(0.0, np.sqrt(dt), size=n_days)
    for t in range(1, n_days):
        x[t] = x[t - 1] - kappa * x[t - 1] * dt + sigma * dW[t]
    return x


def main() -> None:
    logger.info("Gerando plots do Processo Estocástico OU...")

    model = config_00.MODELS[0]
    tas_file = PROCESSED_CMIP6_DIR / f"{model}_tas_historical.nc"

    if not tas_file.exists():
        logger.error(f"Ficheiro {tas_file} não existe. Execute o Módulo 01 primeiro.")
        return

    with xr.open_dataset(tas_file) as ds:
        tas = ds["tas"].compute()

    tas_pt = tas.isel(lat=len(tas.lat) // 2, lon=len(tas.lon) // 2)
    tas_1y = tas_pt.sel(time=slice("1990-01-01", "1990-12-31"))

    logger.info("Decompondo componente sazonal...")
    m_seasonal = estimate_seasonality_only(tas_1y)
    anomaly = tas_1y - m_seasonal

    n_days = len(tas_1y)
    sim_ou = simulate_ou_pure(kappa=0.11, sigma=1.21, n_days=n_days)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    days = np.arange(1, n_days + 1)

    axes[0].plot(days, tas_1y.values, color="#333333", label="T(t) Observada", alpha=0.8)
    axes[0].plot(days, m_seasonal.values, color="#D62728", linewidth=2.5, label="m(t) Sazonal Determinística")
    axes[0].set_ylabel("Temperatura (°C)", fontweight="bold")
    axes[0].set_title("Decomposição 1: Temperatura Observada e Componente Determinística", fontweight="bold")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.4, linestyle="--")

    axes[1].plot(days, anomaly.values, color="#1F77B4", label="X(t) Anomalia Extraída")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Anomalia (°C)", fontweight="bold")
    axes[1].set_title("Decomposição 2: Anomalia Térmica X(t) = T(t) - m(t)", fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.4, linestyle="--")

    axes[2].plot(days, sim_ou, color="#FF7F0E", label="Trajetória Simulada", alpha=0.9)
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].set_ylabel("X(t) Simulado (°C)", fontweight="bold")
    axes[2].set_title(r"Decomposição 3: Simulação OU via Euler-Maruyama ($\kappa=0.11$, $\sigma=1.21$)", fontweight="bold")
    axes[2].set_xlabel("Dia do Ano", fontweight="bold")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.4, linestyle="--")

    fig.tight_layout()
    out_file = FIGURES_DIR / "ou_plot_decomposicao_climatica.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Plot de alta resolução gerado em: {out_file}")


if __name__ == "__main__":
    main()