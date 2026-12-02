"""Módulo 04 - Estresse Climático Contínuo e Mapeamento Topológico no SIN."""
import importlib.util
import logging
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr

CURRENT_DIR = Path(__file__).resolve().parent


def _load_local_config():
    spec = importlib.util.spec_from_file_location("mod04_config", CURRENT_DIR / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cfg = _load_local_config()
WEIGHT_HW = _cfg.WEIGHT_HW
WEIGHT_HP = _cfg.WEIGHT_HP

logger = logging.getLogger(__name__)


def load_real_network(nodes_csv: str | Path, edges_csv: str | Path, hazards: xr.Dataset) -> nx.Graph:
    """Carrega o grafo do SIN e ancora lat/lon nos índices da grade climática CMIP6."""
    df_nodes = pd.read_csv(nodes_csv)
    df_edges = pd.read_csv(edges_csv)
    G = nx.Graph()

    lat_vals = hazards.lat.values
    lon_vals = hazards.lon.values

    for _, row in df_nodes.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])

        lat_idx = int(np.abs(lat_vals - lat).argmin())
        lon_idx = int(np.abs(lon_vals - lon).argmin())

        G.add_node(
            str(row["id"]),
            lat=lat,
            lon=lon,
            lat_idx=lat_idx,
            lon_idx=lon_idx,
            capacity=float(row["capacity"]),
            load=float(row["load"]),
        )

    for _, row in df_edges.iterrows():
        u, v = str(row["source"]), str(row["target"])
        if u in G and v in G:
            G.add_edge(u, v, weight=float(row["weight"]))

    return G


def save_network(G: nx.Graph, path: str | Path) -> None:
    """Exporta a topologia da rede no formato GraphML."""
    nx.write_graphml(G, str(path))


def _format_time_index(time_coord: xr.DataArray) -> pd.Index:
    """Converte o eixo temporal (numpy.datetime64 ou cftime) em índice YYYY-MM-DD."""
    formatted = time_coord.dt.strftime("%Y-%m-%d").values
    return pd.Index(formatted, name="time")

def compute_stress(hazards: xr.Dataset, G: nx.Graph) -> pd.DataFrame:
    """Calcula a matriz contínua de estresse diário S_i(t) para os 43 nós do SIN."""
    hw = hazards["heatwave"].astype(np.float32)
    hp = hazards["heavy_precip"].astype(np.float32)

    stress_xr = (WEIGHT_HW * hw) + (WEIGHT_HP * hp)
    stress_total = stress_xr.transpose("time", "lat", "lon").values

    time_index = _format_time_index(hazards["time"])
    nodes = list(G.nodes())

    lat_indices = np.array([G.nodes[n]["lat_idx"] for n in nodes], dtype=int)
    lon_indices = np.array([G.nodes[n]["lon_idx"] for n in nodes], dtype=int)

    stress_matrix = stress_total[:, lat_indices, lon_indices].astype(np.float32)
    return pd.DataFrame(stress_matrix, index=time_index, columns=nodes)