"""Módulo 06 - Métricas de risco e validação estatística."""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)


def _extract_years(time_values) -> np.ndarray:
    """Extrai o ano civil de forma segura para cftime, datetime64 ou strings ISO."""
    first = time_values[0]
    if hasattr(first, "year"):
        return np.array([t.year for t in time_values], dtype=int)
    return pd.to_datetime(time_values).year.to_numpy(dtype=int)


def load_cascade(path: str | Path, hazards: xr.Dataset | None = None) -> pd.DataFrame:
    """Lê a série contínua de cascata e anexa o eixo de anos civis."""
    df = pd.read_parquet(path)
    if hazards is not None and "time" in hazards.coords and len(hazards.time) == len(df):
        df["year"] = _extract_years(hazards.time.values)
    else:
        df["year"] = pd.Series(df.index).astype(str).str.slice(0, 4).astype(int).values
    return df


def load_hazards(path: str | Path) -> xr.Dataset:
    """Carrega o catálogo contínuo de hazards espaciais."""
    return xr.open_dataset(path)


def block_bootstrap_ci(
    series: np.ndarray,
    stat_fn,
    n_boot: int = 1000,
    block_size: int = 30,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Moving Block Bootstrap: preserva a autocorrelação temporal dos eventos extremos
    para estimar erro padrão e intervalo de confiança de 95% (IC 2.5% - 97.5%).
    Funciona tanto para séries 1D (n,) quanto multivariadas 2D (n, k).
    """
    n = len(series)
    if n <= block_size:
        val = float(stat_fn(series[None, ...])[0])
        return val, val, 0.0

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size + 1

    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]

    # boot_samples tem shape (n_boot, n) para 1D ou (n_boot, n, k) para 2D
    boot_samples = series[indices]
    boot_stats = stat_fn(boot_samples)

    ci_low = float(np.nanpercentile(boot_stats, 2.5))
    ci_high = float(np.nanpercentile(boot_stats, 97.5))
    se = float(np.nanstd(boot_stats, ddof=1))
    return ci_low, ci_high, se


def annual_aggregation(cascade_df: pd.DataFrame, mc_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Agrega métricas anuais contínuas (1850–2100), incluindo bandas de incerteza Monte Carlo."""
    df = cascade_df.copy()
    if "year" not in df.columns:
        df["year"] = pd.Series(df.index).astype(str).str.slice(0, 4).astype(int).values

    if mc_df is not None and len(mc_df) == len(df):
        df["mc_mean"] = mc_df["mc_mean"].values
        df["mc_p05"] = mc_df["mc_p05"].values
        df["mc_p95"] = mc_df["mc_p95"].values

    agg_dict = {
        "frac_failed_max": ("frac_failed", "max"),
        "frac_failed_mean": ("frac_failed", "mean"),
        "n_catastrophic": ("frac_failed", lambda x: int((x > 0.5).sum())),
        "n_days_any_failure": ("frac_failed", lambda x: int((x > 0).sum())),
    }
    if "mc_mean" in df.columns:
        agg_dict["mc_mean"] = ("mc_mean", "mean")
        agg_dict["mc_p05"] = ("mc_p05", "mean")
        agg_dict["mc_p95"] = ("mc_p95", "mean")

    return df.groupby("year").agg(**agg_dict)


def compute_metrics(
    cascade_df: pd.DataFrame,
    hazards: xr.Dataset,
    mc_df: pd.DataFrame | None = None,
    n_boot: int = 1000,
    block_size: int = 30,
) -> tuple[dict, pd.DataFrame]:
    """Calcula métricas contínuas unificadas (1850–2100) com IC 95% via Block Bootstrap."""
    annual = annual_aggregation(cascade_df, mc_df=mc_df)

    ff = cascade_df["frac_failed"].to_numpy(dtype=np.float64)
    pafc = float((annual["n_catastrophic"] > 0).mean()) if len(annual) > 0 else 0.0
    lea = float(ff.mean())
    var_95 = float(np.quantile(ff, 0.95)) if len(ff) > 0 else 0.0
    var_99 = float(np.quantile(ff, 0.99)) if len(ff) > 0 else 0.0

    # Intervalos de confiança via Moving Block Bootstrap (blocos de 30 dias)
    lea_low, lea_high, lea_se = block_bootstrap_ci(
        ff, lambda x: np.mean(x, axis=1), n_boot=n_boot, block_size=block_size
    )
    var99_low, var99_high, _ = block_bootstrap_ci(
        ff, lambda x: np.quantile(x, 0.99, axis=1), n_boot=n_boot, block_size=block_size
    )

    # Probabilidades conjuntas de Hazards na série contínua
    hw = hazards["heatwave"]
    hp = hazards["heavy_precip"]
    n_total = hw.sizes["time"]

    p_hw = float(hw.mean().values)
    p_hp = float(hp.mean().values)
    p_both = float((hw & hp).mean().values)
    ihsh = p_both / (p_hw * p_hp) if (p_hw * p_hp) > 0 else np.nan

    # Bootstrap espacialmente agregado para o IHSH diário (vetorizado no eixo 1)
    hw_daily = hw.mean(dim=["lat", "lon"]).values
    hp_daily = hp.mean(dim=["lat", "lon"]).values
    both_daily = (hw & hp).mean(dim=["lat", "lon"]).values
    stacked = np.column_stack([hw_daily, hp_daily, both_daily])

    def _ihsh_stat(arr: np.ndarray) -> np.ndarray:
        # arr tem shape (n_boot, n_days, 3)
        m_hw = arr[:, :, 0].mean(axis=1)
        m_hp = arr[:, :, 1].mean(axis=1)
        m_both = arr[:, :, 2].mean(axis=1)
        denom = m_hw * m_hp
        return np.divide(m_both, denom, out=np.full_like(m_both, np.nan), where=denom > 0)

    ihsh_low, ihsh_high, ihsh_se = block_bootstrap_ci(
        stacked, _ihsh_stat, n_boot=n_boot, block_size=block_size
    )

    metrics = {
        "periodo": "1850-2100 (Contínuo Unificado)",
        "PAFC": pafc,
        "LEA": lea,
        "LEA_CI95_low": lea_low,
        "LEA_CI95_high": lea_high,
        "LEA_SE": lea_se,
        "VaR_95": var_95,
        "VaR_99": var_99,
        "VaR_99_CI95_low": var99_low,
        "VaR_99_CI95_high": var99_high,
        "p_heatwave": p_hw,
        "p_heavy_precip": p_hp,
        "p_ambos": p_both,
        "IHSH": float(ihsh),
        "IHSH_CI95_low": ihsh_low,
        "IHSH_CI95_high": ihsh_high,
        "IHSH_SE": ihsh_se,
        "n_dias_total": int(n_total),
        "frac_failed_max": float(ff.max()) if len(ff) > 0 else 0.0,
    }
    return metrics, annual