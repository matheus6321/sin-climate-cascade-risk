"""Módulo 00 - Gera a topologia georreferenciada do Sistema Interligado Nacional (SIN)."""
import logging
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from .config import DADOS_REAIS_DIR, FIGURES_DIR
except ImportError:
    from config import DADOS_REAIS_DIR, FIGURES_DIR

logger = logging.getLogger(__name__)


def gerar_rede_sin() -> nx.Graph:
    """Constrói o grafo determinístico do SIN (43 nós), gera a figura e exporta os CSVs."""
    logger.info("Iniciando a modelagem topológica do SIN (43 nós)...")

    nodes_brasil = [
        # --- NORTE ---
        {"id": "Belo_Monte", "lat": -3.1253, "lon": -51.7853, "capacity": 600.0, "load": 20.0},
        {"id": "Tucurui", "lat": -3.8311, "lon": -49.6725, "capacity": 550.0, "load": 20.0},
        {"id": "Manaus", "lat": -3.1190, "lon": -60.0217, "capacity": 220.0, "load": 90.0},
        {"id": "Boa_Vista", "lat": 2.8235, "lon": -60.6758, "capacity": 130.0, "load": 40.0},
        {"id": "Rio_Branco", "lat": -9.9749, "lon": -67.8243, "capacity": 140.0, "load": 45.0},
        {"id": "Porto_Velho", "lat": -8.7612, "lon": -63.9039, "capacity": 180.0, "load": 70.0},
        {"id": "Jirau_Santo_Antonio", "lat": -9.3667, "lon": -64.7833, "capacity": 450.0, "load": 10.0},
        {"id": "Belem", "lat": -1.4558, "lon": -48.4902, "capacity": 200.0, "load": 80.0},
        {"id": "Macapa", "lat": 0.0356, "lon": -51.0705, "capacity": 150.0, "load": 50.0},
        {"id": "Palmas", "lat": -10.1844, "lon": -48.3336, "capacity": 170.0, "load": 60.0},
        {"id": "Manaus_Belem_Mid", "lat": -2.0000, "lon": -54.0000, "capacity": 160.0, "load": 30.0},

        # --- NORDESTE ---
        {"id": "Sao_Luis", "lat": -2.5307, "lon": -44.3068, "capacity": 190.0, "load": 75.0},
        {"id": "Teresina", "lat": -5.0892, "lon": -42.8019, "capacity": 170.0, "load": 60.0},
        {"id": "Fortaleza", "lat": -3.7172, "lon": -38.5433, "capacity": 230.0, "load": 95.0},
        {"id": "Natal", "lat": -5.7945, "lon": -35.2110, "capacity": 160.0, "load": 60.0},
        {"id": "Campina_Grande", "lat": -7.2306, "lon": -35.8811, "capacity": 150.0, "load": 50.0},
        {"id": "Recife", "lat": -8.0476, "lon": -34.8770, "capacity": 220.0, "load": 90.0},
        {"id": "Maceio", "lat": -9.6658, "lon": -35.7353, "capacity": 160.0, "load": 65.0},
        {"id": "Aracaju", "lat": -10.9472, "lon": -37.0731, "capacity": 150.0, "load": 55.0},
        {"id": "Xingo", "lat": -9.6264, "lon": -37.7811, "capacity": 500.0, "load": 15.0},
        {"id": "Salvador", "lat": -12.9714, "lon": -38.5014, "capacity": 280.0, "load": 120.0},
        {"id": "Barreiras", "lat": -12.1449, "lon": -44.9904, "capacity": 160.0, "load": 50.0},

        # --- CENTRO-OESTE ---
        {"id": "Cuiaba", "lat": -15.6014, "lon": -56.0979, "capacity": 190.0, "load": 75.0},
        {"id": "Goiania", "lat": -16.6864, "lon": -49.2643, "capacity": 210.0, "load": 85.0},
        {"id": "Brasilia", "lat": -15.7975, "lon": -47.8919, "capacity": 340.0, "load": 160.0},
        {"id": "Campo_Grande", "lat": -20.4428, "lon": -54.6460, "capacity": 200.0, "load": 80.0},
        {"id": "Serra_da_Mesa", "lat": -13.8356, "lon": -48.3183, "capacity": 450.0, "load": 15.0},
        {"id": "Corumba", "lat": -19.0083, "lon": -57.6533, "capacity": 140.0, "load": 40.0},

        # --- SUDESTE ---
        {"id": "Itumbiara", "lat": -18.4153, "lon": -49.1214, "capacity": 480.0, "load": 20.0},
        {"id": "Uberlandia", "lat": -18.9186, "lon": -48.2772, "capacity": 210.0, "load": 90.0},
        {"id": "Belo_Horizonte", "lat": -19.9167, "lon": -43.9345, "capacity": 380.0, "load": 170.0},
        {"id": "Furnas_Sub", "lat": -20.6750, "lon": -46.3139, "capacity": 500.0, "load": 50.0},
        {"id": "Vitoria", "lat": -20.3155, "lon": -40.3128, "capacity": 210.0, "load": 85.0},
        {"id": "Rio_de_Janeiro", "lat": -22.9068, "lon": -43.1729, "capacity": 400.0, "load": 190.0},
        {"id": "Campinas", "lat": -22.9056, "lon": -47.0608, "capacity": 270.0, "load": 110.0},
        {"id": "Sao_Paulo", "lat": -23.5505, "lon": -46.6333, "capacity": 500.0, "load": 250.0},
        {"id": "Ribeirao_Preto", "lat": -21.1775, "lon": -47.8103, "capacity": 200.0, "load": 80.0},

        # --- SUL ---
        {"id": "Itaipu", "lat": -25.4053, "lon": -54.5881, "capacity": 800.0, "load": 30.0},
        {"id": "Londrina", "lat": -23.3045, "lon": -51.1696, "capacity": 190.0, "load": 75.0},
        {"id": "Curitiba", "lat": -25.4284, "lon": -49.2733, "capacity": 280.0, "load": 120.0},
        {"id": "Florianopolis", "lat": -27.5954, "lon": -48.5480, "capacity": 200.0, "load": 80.0},
        {"id": "Porto_Alegre", "lat": -30.0346, "lon": -51.2177, "capacity": 300.0, "load": 130.0},
        {"id": "Caxias_do_Sul", "lat": -29.1685, "lon": -51.1794, "capacity": 180.0, "load": 70.0},
    ]

    G = nx.Graph()
    for node in nodes_brasil:
        G.add_node(
            node["id"],
            lat=node["lat"],
            lon=node["lon"],
            capacity=node["capacity"],
            load=node["load"],
        )

    # Arestas com malha redundante e corredores energéticos (59 ligações únicas)
    edges_brasil = [
        # Norte
        ("Boa_Vista", "Manaus"), ("Manaus", "Porto_Velho"), ("Porto_Velho", "Rio_Branco"),
        ("Porto_Velho", "Jirau_Santo_Antonio"), ("Porto_Velho", "Cuiaba"), ("Belo_Monte", "Manaus_Belem_Mid"),
        ("Manaus", "Manaus_Belem_Mid"), ("Manaus_Belem_Mid", "Belem"), ("Belem", "Tucurui"),
        ("Tucurui", "Sao_Luis"), ("Belem", "Macapa"), ("Tucurui", "Palmas"), ("Palmas", "Serra_da_Mesa"),

        # Nordeste
        ("Sao_Luis", "Teresina"), ("Teresina", "Fortaleza"), ("Teresina", "Barreiras"),
        ("Fortaleza", "Natal"), ("Natal", "Campina_Grande"), ("Campina_Grande", "Recife"),
        ("Recife", "Maceio"), ("Maceio", "Aracaju"), ("Aracaju", "Xingo"),
        ("Recife", "Xingo"), ("Xingo", "Salvador"), ("Teresina", "Xingo"),
        ("Barreiras", "Salvador"), ("Barreiras", "Brasilia"),

        # Centro-Oeste / Norte-Sul
        ("Cuiaba", "Campo_Grande"), ("Corumba", "Campo_Grande"), ("Belo_Monte", "Serra_da_Mesa"),
        ("Serra_da_Mesa", "Brasilia"), ("Brasilia", "Goiania"), ("Goiania", "Itumbiara"),
        ("Goiania", "Uberlandia"), ("Cuiaba", "Goiania"), ("Palmas", "Brasilia"),

        # Sudeste / Sul
        ("Itumbiara", "Uberlandia"), ("Uberlandia", "Ribeirao_Preto"), ("Ribeirao_Preto", "Campinas"),
        ("Itumbiara", "Furnas_Sub"), ("Serra_da_Mesa", "Itumbiara"), ("Salvador", "Belo_Horizonte"),
        ("Belo_Horizonte", "Furnas_Sub"), ("Furnas_Sub", "Sao_Paulo"), ("Furnas_Sub", "Campinas"),
        ("Belo_Horizonte", "Vitoria"), ("Vitoria", "Rio_de_Janeiro"), ("Belo_Horizonte", "Rio_de_Janeiro"),
        ("Rio_de_Janeiro", "Sao_Paulo"), ("Sao_Paulo", "Campinas"),
        ("Campo_Grande", "Itaipu"), ("Itaipu", "Londrina"), ("Londrina", "Curitiba"),
        ("Itaipu", "Sao_Paulo"), ("Itaipu", "Curitiba"), ("Curitiba", "Florianopolis"),
        ("Florianopolis", "Porto_Alegre"), ("Porto_Alegre", "Caxias_do_Sul"), ("Curitiba", "Caxias_do_Sul"),
    ]

    for u, v in edges_brasil:
        if u in G and v in G:
            lat1, lon1 = G.nodes[u]["lat"], G.nodes[u]["lon"]
            lat2, lon2 = G.nodes[v]["lat"], G.nodes[v]["lon"]
            dist = float(np.hypot(lat1 - lat2, lon1 - lon2))
            G.add_edge(u, v, weight=dist)

    logger.info(f"Grafo SIN construído: {G.number_of_nodes()} nós e {G.number_of_edges()} arestas.")

    # Plot detalhado de alta densidade
    fig, ax = plt.subplots(figsize=(12, 14))
    pos = {node: (data["lon"], data["lat"]) for node, data in G.nodes(data=True)}

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#555555", width=1.0, alpha=0.5)

    node_sizes = [G.nodes[n]["capacity"] * 1.8 for n in G.nodes()]
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color="#2ca02c",
        alpha=0.9,
        edgecolors="white",
    )

    nx.draw_networkx_labels(
        G,
        pos,
        ax=ax,
        font_size=6,
        font_family="sans-serif",
        font_weight="bold",
        font_color="#111111",
    )

    ax.set_title("Rede Elétrica Nacional Expandida - Brasil (SIN Completo)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude (°W)", fontsize=10)
    ax.set_ylabel("Latitude (°S)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_facecolor("#f9f9f9")
    fig.patch.set_facecolor("white")

    fig_path = FIGURES_DIR / "rede_nacional_completa.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Plot da rede completa salvo em: {fig_path}")

    # Exportar os dados para CSV
    df_nodes = pd.DataFrame([
        {"id": n, "lat": d["lat"], "lon": d["lon"], "capacity": d["capacity"], "load": d["load"]}
        for n, d in G.nodes(data=True)
    ])
    df_nodes.to_csv(DADOS_REAIS_DIR / "nos.csv", index=False)

    df_edges = pd.DataFrame([
        {"source": u, "target": v, "weight": d["weight"]}
        for u, v, d in G.edges(data=True)
    ])
    df_edges.to_csv(DADOS_REAIS_DIR / "arestas.csv", index=False)

    logger.info(f"Matrizes 'nos.csv' e 'arestas.csv' salvas com sucesso em: {DADOS_REAIS_DIR}")
    return G


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    gerar_rede_sin()