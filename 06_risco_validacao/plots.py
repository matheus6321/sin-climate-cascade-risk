"""Módulo 06 - Gráficos contínuos unificados (2000–2100) com bandas de incerteza."""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def plot_all(annual: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    """Gera o conjunto completo de figuras estatísticas contínuas (2000–2100)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evolução Contínua (2000–2100) com Bandas Monte Carlo OU (5%-95%)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(annual.index, annual["frac_failed_mean"], color="#1F77B4", linewidth=2, label="Trajetória Base (Média Anual)")

    if "mc_p05" in annual.columns and "mc_p95" in annual.columns:
        ax.fill_between(
            annual.index,
            annual["mc_p05"],
            annual["mc_p95"],
            color="#1F77B4",
            alpha=0.22,
            label="IC 90% Monte Carlo (Estocástica OU)",
        )

    ax.axvline(2015, color="#D62728", linestyle="--", linewidth=1.4, label="Transição Histórico → SSP5-8.5 (2015)")
    ax.set_title("Evolução Contínua da Fração Média de Nós Falhados no SIN (2000–2100)", fontweight="bold")
    ax.set_xlabel("Ano", fontweight="bold")
    ax.set_ylabel("Fração Média Falhada", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.4, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / "annual_failure_continuous.png", dpi=300)
    plt.close(fig)

    # 2. Dias com falha por ano (2000–2100)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(annual.index, annual["n_days_any_failure"], color="#FF7F0E", linewidth=2)
    ax.axvline(2015, color="#D62728", linestyle="--", linewidth=1.4, label="Transição Histórico → SSP5-8.5 (2015)")
    ax.set_title("Dias Anuais com Ocorrência de Falha na Rede (2000–2100)", fontweight="bold")
    ax.set_xlabel("Ano", fontweight="bold")
    ax.set_ylabel("Número de Dias", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.4, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / "annual_days_failure_continuous.png", dpi=300)
    plt.close(fig)

    # 3. Distribuição da fração máxima de falha
    ff = annual["frac_failed_max"].values
    ff_pos = ff[ff > 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if len(ff_pos) > 0:
        ax.hist(ff_pos, bins=20, color="#9467BD", alpha=0.85, edgecolor="black")
    else:
        ax.text(
            0.5,
            0.5,
            "Nenhuma falha registrada no período",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Distribuição Anual da Fração Máxima Comprometida (2000–2100)", fontweight="bold")
    ax.set_xlabel("Fração Máxima Falhada", fontweight="bold")
    ax.set_ylabel("Contagem de Anos", fontweight="bold")
    ax.grid(alpha=0.4, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_dir / "distribution_max_failure_continuous.png", dpi=300)
    plt.close(fig)

    # 4. Dependência Multi-Hazard e IHSH com IC 95%
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = ["P(Heatwave)", "P(Heavy Precip)", "P(Ambos)", "P(hw) * P(hp)"]
    values = [
        metrics["p_heatwave"],
        metrics["p_heavy_precip"],
        metrics["p_ambos"],
        metrics["p_heatwave"] * metrics["p_heavy_precip"],
    ]
    colors = ["#FF7F0E", "#1F77B4", "#D62728", "#7F7F7F"]

    bars = ax.bar(labels, values, color=colors, alpha=0.85, edgecolor="black", width=0.58)
    ax.set_ylabel("Probabilidade Conjunta", fontweight="bold")
    ax.set_title(
        f"Dependência Multi-Hazard (2000–2100 | IHSH = {metrics['IHSH']:.2f} "
        f"[{metrics['IHSH_CI95_low']:.2f}, {metrics['IHSH_CI95_high']:.2f}])",
        fontweight="bold",
    )
    ax.grid(alpha=0.4, axis="y", linestyle="--")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontweight="bold")

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_dir / "hazard_dependence_continuous.png", dpi=300)
    plt.close(fig)
    logger.info("  [SUCESSO] Gráficos contínuos (2000–2100) renderizados em alta definição.")