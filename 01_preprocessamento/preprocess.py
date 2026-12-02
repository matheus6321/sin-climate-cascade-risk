"""Módulo 01 - Funções de pré-processamento, normalização e fusão contínua CMIP6."""
import importlib.util
import logging
from pathlib import Path
import xarray as xr

CURRENT_DIR = Path(__file__).resolve().parent


def _load_local_config():
    spec = importlib.util.spec_from_file_location("mod01_config", CURRENT_DIR / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cfg = _load_local_config()
DOMAIN_BBOX = _cfg.DOMAIN_BBOX
TRANSITION_DATE = _cfg.TRANSITION_DATE

logger = logging.getLogger(__name__)


def convert_units(ds: xr.Dataset, variable: str) -> xr.Dataset:
    """Converte unidades termodinâmicas e de fluxo: K -> degC, kg/m2/s -> mm/dia."""
    if variable == "tas":
        ds["tas"] = ds["tas"] - 273.15
        ds["tas"].attrs["units"] = "degC"
        ds["tas"].attrs["long_name"] = "Temperatura da Superfície (Celsius)"

    elif variable == "pr":
        ds["pr"] = (ds["pr"] * 86400.0).clip(min=0.0)
        ds["pr"].attrs["units"] = "mm/day"
        ds["pr"].attrs["long_name"] = "Precipitação Diária (mm/dia)"

    return ds


def fix_calendar(ds: xr.Dataset) -> xr.Dataset:
    """Padroniza o calendário para proleptic_gregorian e interpola eventuais gaps bissextos."""
    try:
        cal = ds.time.dt.calendar
        if cal != "proleptic_gregorian":
            ds = ds.convert_calendar("proleptic_gregorian", use_cftime=True)
            if ds.isnull().any():
                ds = ds.interpolate_na(dim="time", method="linear")
    except Exception as e:
        logger.warning(f"Aviso ao converter calendário: {e}. Mantendo calendário original.")
    return ds


def normalize_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Normaliza as longitudes de [0, 360] para [-180, 180] para cruzar com a topologia do SIN."""
    if float(ds["lon"].max()) > 180.0:
        logger.debug("Normalizando longitude de [0, 360] para [-180, 180].")
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0))
        ds = ds.sortby("lon")
    return ds


def crop_spatial_domain(ds: xr.Dataset) -> xr.Dataset:
    """Recorta o domínio espacial para focar estritamente no Brasil (SIN)."""
    ds = ds.sortby("lat").sortby("lon")
    return ds.sel(
        lat=slice(DOMAIN_BBOX["lat_min"], DOMAIN_BBOX["lat_max"]),
        lon=slice(DOMAIN_BBOX["lon_min"], DOMAIN_BBOX["lon_max"]),
    )


def drop_extra_coords(ds: xr.Dataset, variable: str) -> xr.Dataset:
    """Remove coordenadas e variáveis auxiliares indesejadas (height, bnds, etc.)."""
    keep = {"time", "lat", "lon", variable}
    drop_coords = [c for c in ds.coords if c not in keep]
    drop_vars = [v for v in ds.data_vars if v != variable]
    to_drop = drop_coords + drop_vars

    if to_drop:
        ds = ds.drop_vars(to_drop, errors="ignore")
    return ds


def preprocess_single(ds: xr.Dataset, variable: str) -> xr.Dataset:
    """Pipeline completo de pré-processamento para um Dataset xarray."""
    ds = normalize_longitude(ds)
    ds = crop_spatial_domain(ds)
    ds = fix_calendar(ds)
    ds = convert_units(ds, variable)
    ds = drop_extra_coords(ds, variable)
    return ds


def build_continuous_series(datasets_by_scenario: dict[str, xr.Dataset], variable: str) -> xr.Dataset:
    """
    Concatena os cenários ('historical' + 'ssp585') e recorta a série contínua
    para o século XXI (2000-01-01 a 2100-12-31), removendo duplicatas na fronteira.
    """
    ordered_keys = [k for k in ["historical", "ssp585"] if k in datasets_by_scenario]
    other_keys = [k for k in datasets_by_scenario if k not in ordered_keys]
    ordered_keys.extend(other_keys)

    ds_list = [datasets_by_scenario[k] for k in ordered_keys]
    ds_cont = xr.concat(ds_list, dim="time").sortby("time")
    ds_cont = ds_cont.drop_duplicates(dim="time", keep="first")
    ds_cont = ds_cont.sel(time=slice(_cfg.CONTINUOUS_START_DATE, _cfg.CONTINUOUS_END_DATE))

    ds_cont.attrs["scenarios_merged"] = " + ".join(ordered_keys)
    ds_cont.attrs["start_date"] = _cfg.CONTINUOUS_START_DATE
    ds_cont.attrs["end_date"] = _cfg.CONTINUOUS_END_DATE
    ds_cont.attrs["transition_date"] = TRANSITION_DATE
    ds_cont[variable].attrs["long_name"] = (
        f"{ds_cont[variable].attrs.get('long_name', variable)} — Série Contínua (2000–2100)"
    )
    return ds_cont