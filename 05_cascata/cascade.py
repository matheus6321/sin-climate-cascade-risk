"""Módulo 05 - Cascata Motter-Lai contínua, Monte Carlo OU e rastreamento nodal."""
import logging
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)


def load_network(path: str | Path) -> nx.Graph:
    """Carrega o grafo GraphML preservando coordenadas geográficas e índices de grade."""
    G = nx.read_graphml(str(path))
    for n in G.nodes():
        G.nodes[n]["load"] = float(G.nodes[n]["load"])
        G.nodes[n]["capacity"] = float(G.nodes[n].get("capacity", 0.0))
        G.nodes[n]["lat_idx"] = int(G.nodes[n]["lat_idx"])
        G.nodes[n]["lon_idx"] = int(G.nodes[n]["lon_idx"])
        if "lat" in G.nodes[n]:
            G.nodes[n]["lat"] = float(G.nodes[n]["lat"])
        if "lon" in G.nodes[n]:
            G.nodes[n]["lon"] = float(G.nodes[n]["lon"])
    return G


def apply_manual_capacity(G: nx.Graph) -> None:
    """Define a carga base e capacidade nominal para os 43 nós críticos do SIN."""
    manual_config = {
        # --- NORTE ---
        "Belo_Monte":          {"load": 20.0,  "capacity": 600.0},
        "Tucurui":             {"load": 20.0,  "capacity": 550.0},
        "Manaus":              {"load": 90.0,  "capacity": 220.0},
        "Boa_Vista":           {"load": 40.0,  "capacity": 130.0},
        "Rio_Branco":          {"load": 45.0,  "capacity": 140.0},
        "Porto_Velho":         {"load": 70.0,  "capacity": 180.0},
        "Jirau_Santo_Antonio": {"load": 10.0,  "capacity": 450.0},
        "Belem":               {"load": 80.0,  "capacity": 200.0},
        "Macapa":              {"load": 50.0,  "capacity": 150.0},
        "Palmas":              {"load": 60.0,  "capacity": 170.0},
        "Manaus_Belem_Mid":    {"load": 30.0,  "capacity": 160.0},

        # --- NORDESTE ---
        "Sao_Luis":            {"load": 75.0,  "capacity": 190.0},
        "Teresina":            {"load": 60.0,  "capacity": 170.0},
        "Fortaleza":           {"load": 95.0,  "capacity": 230.0},
        "Natal":               {"load": 60.0,  "capacity": 160.0},
        "Campina_Grande":      {"load": 50.0,  "capacity": 150.0},
        "Recife":              {"load": 90.0,  "capacity": 220.0},
        "Maceio":              {"load": 65.0,  "capacity": 160.0},
        "Aracaju":             {"load": 55.0,  "capacity": 150.0},
        "Xingo":               {"load": 15.0,  "capacity": 500.0},
        "Salvador":            {"load": 120.0, "capacity": 280.0},
        "Barreiras":           {"load": 50.0,  "capacity": 160.0},

        # --- CENTRO-OESTE ---
        "Cuiaba":              {"load": 75.0,  "capacity": 190.0},
        "Goiania":             {"load": 85.0,  "capacity": 210.0},
        "Brasilia":            {"load": 160.0, "capacity": 340.0},
        "Campo_Grande":        {"load": 80.0,  "capacity": 200.0},
        "Serra_da_Mesa":       {"load": 15.0,  "capacity": 450.0},
        "Corumba":             {"load": 40.0,  "capacity": 140.0},

        # --- SUDESTE ---
        "Itumbiara":           {"load": 20.0,  "capacity": 480.0},
        "Uberlandia":          {"load": 90.0,  "capacity": 210.0},
        "Belo_Horizonte":      {"load": 170.0, "capacity": 380.0},
        "Furnas_Sub":          {"load": 50.0,  "capacity": 500.0},
        "Vitoria":             {"load": 85.0,  "capacity": 210.0},
        "Rio_de_Janeiro":      {"load": 190.0, "capacity": 400.0},
        "Campinas":            {"load": 110.0, "capacity": 270.0},
        "Sao_Paulo":           {"load": 250.0, "capacity": 500.0},
        "Ribeirao_Preto":      {"load": 80.0,  "capacity": 200.0},

        # --- SUL ---
        "Itaipu":              {"load": 30.0,  "capacity": 800.0},
        "Londrina":            {"load": 75.0,  "capacity": 190.0},
        "Curitiba":            {"load": 120.0, "capacity": 280.0},
        "Florianopolis":       {"load": 80.0,  "capacity": 200.0},
        "Porto_Alegre":        {"load": 130.0, "capacity": 300.0},
        "Caxias_do_Sul":       {"load": 70.0,  "capacity": 180.0},
    }

    for n in G.nodes():
        if n in manual_config:
            G.nodes[n]["load"] = manual_config[n]["load"]
            G.nodes[n]["capacity"] = manual_config[n]["capacity"]
        else:
            load = G.nodes[n]["load"]
            G.nodes[n]["capacity"] = load * 1.50

    logger.info("  -> Configuração determinística das UHEs e Subestações aplicada.")


def _prepare_network_arrays(G: nx.Graph):
    """Extrai estruturas NumPy pré-alocadas para simulação ultrarrápida."""
    nodes_order = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes_order)}
    base_load = np.array([G.nodes[n]["load"] for n in nodes_order], dtype=np.float64)
    base_cap = np.array([G.nodes[n]["capacity"] for n in nodes_order], dtype=np.float64)
    adj_indices = [
        np.array([node_to_idx[v] for v in G.neighbors(n)], dtype=int)
        for n in nodes_order
    ]
    return nodes_order, base_load, base_cap, adj_indices


def _simulate_cascade_day_fast(
    base_load: np.ndarray,
    base_cap: np.ndarray,
    adj_indices: list[np.ndarray],
    effective_stress: np.ndarray,
    alpha: float = 0.25,
    emergency_margin: float = 1.20,
    max_iter: int = 6,
) -> tuple[np.ndarray, float, int]:
    """
    Núcleo rápido em NumPy da cascata intra-diária com proteção ERAC
    e margem térmica de emergência (120%). Retorna (máscara_falha, fração, iterações).
    """
    trip_cap = base_cap * emergency_margin
    load = base_load + effective_stress
    n_nodes = len(base_load)
    failed = np.zeros(n_nodes, dtype=bool)

    if not np.any(load > trip_cap):
        return failed, 0.0, 1

    iters = 1
    for it in range(max_iter):
        iters = it + 1
        new_fail_idx = np.flatnonzero((~failed) & (load > trip_cap))
        if len(new_fail_idx) == 0:
            break

        failed[new_fail_idx] = True
        for idx in new_fail_idx:
            nbrs = adj_indices[idx]
            alive_nbrs = nbrs[~failed[nbrs]]
            if len(alive_nbrs) == 0:
                continue
            excess = max(0.0, load[idx] - base_cap[idx])
            share = (alpha * excess) / len(alive_nbrs)
            load[alive_nbrs] += share

    return failed, float(failed.sum()) / n_nodes, iters


def _simulate_cascade_day_nodes(
    base_load: np.ndarray,
    base_cap: np.ndarray,
    adj_indices: list[np.ndarray],
    effective_stress: np.ndarray,
    alpha: float = 0.25,
    emergency_margin: float = 1.20,
    max_iter: int = 6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Retorna carga final L_i(t) e máscara booleana de falha F_i(t) de cada nó (para animação)."""
    trip_cap = base_cap * emergency_margin
    load = base_load + effective_stress
    n_nodes = len(base_load)
    failed = np.zeros(n_nodes, dtype=bool)

    if not np.any(load > trip_cap):
        return load, failed, 1

    iters = 1
    for it in range(max_iter):
        iters = it + 1
        new_fail_idx = np.flatnonzero((~failed) & (load > trip_cap))
        if len(new_fail_idx) == 0:
            break

        failed[new_fail_idx] = True
        for idx in new_fail_idx:
            nbrs = adj_indices[idx]
            alive_nbrs = nbrs[~failed[nbrs]]
            if len(alive_nbrs) == 0:
                continue
            excess = max(0.0, load[idx] - base_cap[idx])
            share = (alpha * excess) / len(alive_nbrs)
            load[alive_nbrs] += share

    return load, failed, iters


def simulate_cascade(
    stress_df: pd.DataFrame,
    G: nx.Graph,
    alpha: float = 0.25,
    scale: float = 52.0,
    decay: float = 0.60,
    emergency_margin: float = 1.20,
    activation_threshold: float = 0.35,
) -> pd.DataFrame:
    """
    Simula falhas em cascata no SIN com proteção de ilhamento (ERAC),
    margem térmica de emergência (120%) e limiar de ativação climática.
    """
    nodes_order, base_load, base_cap, adj_indices = _prepare_network_arrays(G)
    stress_arr = stress_df[[str(n) for n in nodes_order]].to_numpy(dtype=np.float64)
    n_days, n_nodes = stress_arr.shape

    state = np.zeros(n_nodes, dtype=np.float64)
    frac_failed = np.zeros(n_days, dtype=np.float64)
    n_failed_arr = np.zeros(n_days, dtype=int)
    iters_arr = np.zeros(n_days, dtype=int)

    for t in range(n_days):
        raw_s = np.maximum(0.0, stress_arr[t] - activation_threshold)
        state = (decay * state) + raw_s
        effective_stress = state * scale

        failed_t, frac_t, iters_t = _simulate_cascade_day_fast(
            base_load,
            base_cap,
            adj_indices,
            effective_stress,
            alpha=alpha,
            emergency_margin=emergency_margin,
        )
        # Recomposição parcial no ciclo diário (atuação do ONS)
        state[failed_t] *= 0.35

        n_failed_arr[t] = int(failed_t.sum())
        frac_failed[t] = frac_t
        iters_arr[t] = iters_t

    return pd.DataFrame(
        {
            "n_failed": n_failed_arr,
            "frac_failed": frac_failed,
            "cascade_iters": iters_arr,
        },
        index=stress_df.index,
    )


def simulate_cascade_detailed(
    stress_df: pd.DataFrame,
    G: nx.Graph,
    alpha: float = 0.25,
    scale: float = 52.0,
    decay: float = 0.60,
    emergency_margin: float = 1.20,
    activation_threshold: float = 0.35,
) -> dict:
    """
    Simula a cascata retornando matrizes completas dia-a-dia por nó:
    - load_ratio: L_i(t) / C_i (utilização estrutural de cada nó)
    - failed_mask: bool (N_dias x N_nós)
    - frac_failed: fração diária da rede colapsada
    """
    nodes_order, base_load, base_cap, adj_indices = _prepare_network_arrays(G)
    stress_arr = stress_df[[str(n) for n in nodes_order]].to_numpy(dtype=np.float64)
    n_days, n_nodes = stress_arr.shape

    load_ratio_mat = np.zeros((n_days, n_nodes), dtype=np.float32)
    failed_mat = np.zeros((n_days, n_nodes), dtype=bool)
    frac_failed = np.zeros(n_days, dtype=np.float32)
    state = np.zeros(n_nodes, dtype=np.float64)

    for t in range(n_days):
        raw_s = np.maximum(0.0, stress_arr[t] - activation_threshold)
        state = (decay * state) + raw_s
        effective_stress = state * scale

        load_t, failed_t, _ = _simulate_cascade_day_nodes(
            base_load,
            base_cap,
            adj_indices,
            effective_stress,
            alpha=alpha,
            emergency_margin=emergency_margin,
        )
        state[failed_t] *= 0.35

        load_ratio_mat[t] = (load_t / base_cap).astype(np.float32)
        failed_mat[t] = failed_t
        frac_failed[t] = float(failed_t.sum()) / n_nodes

    return {
        "nodes": nodes_order,
        "times": stress_df.index.to_numpy(),
        "load_ratio": load_ratio_mat,
        "failed_mask": failed_mat,
        "frac_failed": frac_failed,
    }


def simulate_monte_carlo_ou(
    stress_df: pd.DataFrame,
    G: nx.Graph,
    ou_ds: xr.Dataset,
    n_realizations: int = 200,
    alpha: float = 0.25,
    scale: float = 52.0,
    decay: float = 0.60,
    emergency_margin: float = 1.20,
    activation_threshold: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Ensemble de Monte Carlo (N realizações) acoplando flutuações estocásticas
    exatas de Ornstein-Uhlenbeck X_i(t+1) = exp(-kappa*dt)*X_i(t) + sigma_d * Z
    ao estresse climatológico S_i(t) de cada subestação do SIN.
    """
    nodes_order, base_load, base_cap, adj_indices = _prepare_network_arrays(G)
    stress_arr = stress_df[[str(n) for n in nodes_order]].to_numpy(dtype=np.float64)
    n_days, n_nodes = stress_arr.shape

    # Extrai parâmetros OU calibrados nos índices de grade de cada nó
    kappa_n = np.zeros(n_nodes, dtype=np.float64)
    sigma_n = np.zeros(n_nodes, dtype=np.float64)
    for i, n in enumerate(nodes_order):
        li = G.nodes[n]["lat_idx"]
        lj = G.nodes[n]["lon_idx"]
        k_val = float(ou_ds["kappa"].isel(lat=li, lon=lj).values)
        s_val = float(ou_ds["sigma"].isel(lat=li, lon=lj).values)
        kappa_n[i] = k_val if np.isfinite(k_val) and k_val > 0 else 0.15
        sigma_n[i] = s_val if np.isfinite(s_val) and s_val > 0 else 1.0

    # Discretização exata do Processo OU (dt = 1 dia)
    phi = np.exp(-kappa_n)
    ou_step_std = sigma_n * np.sqrt((1.0 - phi ** 2) / (2.0 * kappa_n))
    # Desvio padrão estacionário da anomalia para normalizar perturbações adimensionais
    ou_stat_std = sigma_n / np.sqrt(2.0 * kappa_n)

    rng = np.random.default_rng(seed)
    mc_frac = np.zeros((n_realizations, n_days), dtype=np.float32)

    logger.info(f"  -> Executando Ensemble Monte Carlo OU ({n_realizations} realizações x {n_days} dias)...")

    for r in range(n_realizations):
        x_ou = rng.normal(0.0, ou_stat_std)
        state = np.zeros(n_nodes, dtype=np.float64)
        noise = rng.standard_normal((n_days, n_nodes)) * ou_step_std

        for t in range(n_days):
            x_ou = phi * x_ou + noise[t]
            # Perturbação estocástica positiva modulada pela persistência OU
            ou_perturbation = np.maximum(0.0, x_ou / ou_stat_std) * 0.15
            s_eff = stress_arr[t] * (1.0 + ou_perturbation)
            raw_s = np.maximum(0.0, s_eff - activation_threshold)
            state = (decay * state) + raw_s
            effective_stress = state * scale

            failed_t, frac, _ = _simulate_cascade_day_fast(
                base_load,
                base_cap,
                adj_indices,
                effective_stress,
                alpha=alpha,
                emergency_margin=emergency_margin,
            )
            state[failed_t] *= 0.35
            mc_frac[r, t] = frac

    return pd.DataFrame(
        {
            "mc_mean": np.mean(mc_frac, axis=0),
            "mc_median": np.median(mc_frac, axis=0),
            "mc_p05": np.percentile(mc_frac, 5, axis=0),
            "mc_p95": np.percentile(mc_frac, 95, axis=0),
        },
        index=stress_df.index,
    )