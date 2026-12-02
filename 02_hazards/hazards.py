"""Módulo 02 - Extração vetorizada de hazards com janela climatológica ETCCDI de 15 dias."""
import importlib.util
import logging
from pathlib import Path
import numpy as np
import xarray as xr

CURRENT_DIR = Path(__file__).resolve().parent


def _load_local_config():
    spec = importlib.util.spec_from_file_location("mod02_config", CURRENT_DIR / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cfg = _load_local_config()
logger = logging.getLogger(__name__)


def percentile_threshold(
    da: xr.DataArray,
    percentile: float,
    baseline: tuple[str, str],
    baseline_da: xr.DataArray | None = None,
    window_days: int = 15,
) -> xr.DataArray:
    """
    Calcula o limiar percentil por dia do ano (Day of Year) no período baseline (1961–1990)
    utilizando janela móvel circular de `window_days` dias (padrão ETCCDI: 15 dias).
    """
    ref_da = baseline_da if baseline_da is not None else da
    baseline_subset = ref_da.sel(time=slice(baseline[0], baseline[1])).compute()

    doy_vals = baseline_subset.time.dt.dayofyear.values
    data_vals = baseline_subset.values  # (n_time, n_lat, n_lon)
    half_win = window_days // 2

    n_lat, n_lon = data_vals.shape[1], data_vals.shape[2]
    thresh_arr = np.full((366, n_lat, n_lon), np.nan, dtype=np.float32)

    for d in range(1, 367):
        # Distância circular no ano (1..365/366)
        diff = np.abs(doy_vals - d)
        circ_diff = np.minimum(diff, 365 - diff)
        mask = circ_diff <= half_win
        if np.any(mask):
            thresh_arr[d - 1] = np.nanpercentile(data_vals[mask], percentile, axis=0)

    threshold = xr.DataArray(
        thresh_arr,
        coords={
            "dayofyear": np.arange(1, 367),
            "lat": baseline_subset.lat,
            "lon": baseline_subset.lon,
        },
        dims=["dayofyear", "lat", "lon"],
    )
    return threshold


def identify_heatwaves(
    tas: xr.DataArray,
    percentile: float = 90,
    min_days: int = 3,
    baseline: tuple[str, str] = ("1961-01-01", "1990-12-31"),
    tas_hist: xr.DataArray | None = None,
    window_days: int = 15,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Identifica ondas de calor (T > P90 por >= min_days consecutivos) e intensidade excedente."""
    thresh = percentile_threshold(
        tas, percentile, baseline, baseline_da=tas_hist, window_days=window_days
    )
    thresh_aligned = thresh.sel(dayofyear=tas.time.dt.dayofyear)
    exceed = tas > thresh_aligned

    run_end = exceed.rolling(time=min_days, min_periods=min_days).sum() == min_days

    heatwave = run_end.copy()
    for i in range(1, min_days):
        heatwave = heatwave | run_end.shift(time=-i, fill_value=False)

    heatwave = heatwave.fillna(False).astype(bool)
    heatwave.name = "heatwave"
    heatwave.attrs["description"] = (
        f"Heatwave mask: >= {min_days} consecutive days > {percentile}th percentile (ETCCDI {window_days}d window)"
    )

    # Intensidade excedente (°C acima do limiar P90 durante eventos de onda de calor)
    hw_intensity = xr.where(heatwave, (tas - thresh_aligned).clip(min=0.0), 0.0).astype(np.float32)
    hw_intensity.name = "hw_intensity"
    hw_intensity.attrs["units"] = "degC"

    return heatwave, hw_intensity, thresh


def identify_heavy_precip(
    pr: xr.DataArray,
    percentile: float = 95,
    baseline: tuple[str, str] = ("1961-01-01", "1990-12-31"),
    pr_hist: xr.DataArray | None = None,
    window_days: int = 15,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Identifica eventos de precipitação extrema (pr > P95 do baseline) e razão de intensidade."""
    thresh = percentile_threshold(
        pr, percentile, baseline, baseline_da=pr_hist, window_days=window_days
    )
    thresh_aligned = thresh.sel(dayofyear=pr.time.dt.dayofyear)

    heavy = (pr > thresh_aligned).fillna(False).astype(bool)
    heavy.name = "heavy_precip"
    heavy.attrs["description"] = (
        f"Heavy precipitation mask: > {percentile}th percentile (ETCCDI {window_days}d window)"
    )

    hp_intensity = xr.where(heavy, (pr - thresh_aligned).clip(min=0.0), 0.0).astype(np.float32)
    hp_intensity.name = "hp_intensity"
    hp_intensity.attrs["units"] = "mm/day"

    return heavy, hp_intensity, thresh


def build_hazard_catalog(
    tas: xr.DataArray,
    pr: xr.DataArray,
    tas_hist: xr.DataArray | None = None,
    pr_hist: xr.DataArray | None = None,
) -> xr.Dataset:
    """Monta o catálogo espacial contínuo combinando ondas de calor e chuvas extremas."""
    baseline_tuple = (_cfg.BASELINE_START, _cfg.BASELINE_END)
    win = _cfg.CLIMATOLOGY_WINDOW_DAYS

    logger.info(
        f"  -> Processando ondas de calor (>{_cfg.HEATWAVE_PCT}th perc, {_cfg.HEATWAVE_MIN_DAYS}+ dias, janela {win}d)..."
    )
    hw, hw_int, _ = identify_heatwaves(
        tas,
        percentile=_cfg.HEATWAVE_PCT,
        min_days=_cfg.HEATWAVE_MIN_DAYS,
        baseline=baseline_tuple,
        tas_hist=tas_hist,
        window_days=win,
    )

    logger.info(f"  -> Processando chuvas extremas (>{_cfg.HEAVY_PRECIP_PCT}th perc, janela {win}d)...")
    hp, hp_int, _ = identify_heavy_precip(
        pr,
        percentile=_cfg.HEAVY_PRECIP_PCT,
        baseline=baseline_tuple,
        pr_hist=pr_hist,
        window_days=win,
    )

    return xr.Dataset({
        "heatwave": hw,
        "heavy_precip": hp,
        "hw_intensity": hw_int,
        "hp_intensity": hp_int,
    })