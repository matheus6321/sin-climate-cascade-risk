"""Módulo 00 - Loader padronizado para conjuntos de dados CMIP6."""
import logging
import sys
from pathlib import Path
import xarray as xr

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from .config import CMIP6_ROOT, MODELS, SCENARIOS, VARIABLES
except ImportError:
    from config import CMIP6_ROOT, MODELS, SCENARIOS, VARIABLES

logger = logging.getLogger(__name__)


def find_files(model: str, variable: str, scenario: str) -> list[Path]:
    """Busca e ordena arquivos NetCDF do CMIP6 correspondentes aos parâmetros."""
    pattern = f"{variable}_day_{model}_{scenario}_*.nc"
    return sorted(CMIP6_ROOT.glob(pattern))


def load_cmip6(model: str, variable: str, scenario: str, chunks: dict | None = None) -> xr.Dataset:
    """Abre coleções multi-arquivo do CMIP6 com suporte a cftime e Dask."""
    files = find_files(model, variable, scenario)
    if not files:
        raise FileNotFoundError(
            f"Nenhum arquivo encontrado em '{CMIP6_ROOT}' para o padrão: "
            f"{variable}_day_{model}_{scenario}_*.nc"
        )
    logger.info(f"{model}/{variable}/{scenario}: {len(files)} arquivo(s) encontrado(s)")

    if chunks is None:
        chunks = {"time": 365}

    return xr.open_mfdataset(
        files,
        use_cftime=True,
        combine="by_coords",
        chunks=chunks,
    )


def inspect_available() -> dict[str, str]:
    """Inspeciona quais combinações modelo/variável/cenário estão disponíveis em disco."""
    logger.info(f"Inspecionando diretório CMIP6: {CMIP6_ROOT}")
    if not CMIP6_ROOT.exists():
        logger.error(f"Pasta não existe: {CMIP6_ROOT}")
        return {}

    available = {}
    for model in MODELS:
        for var in VARIABLES:
            for scen in SCENARIOS:
                files = find_files(model, var, scen)
                if files:
                    available[f"{model}/{var}/{scen}"] = f"{len(files)} arquivo(s) (ex: {files[0].name})"

    for key, info in available.items():
        logger.info(f"  [OK] {key}: {info}")
    return available