"""Módulo 05 - Gráficos calibrados da varredura paramétrica e transição de fase do SIN."""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def plot_heatmaps(df: pd.DataFrame, out_dir: Path) -> None:
    """Gera heatmaps para as métricas de colapso estrutural."""
    metrics = [
        ("mean_frac", "Fração Média Falhada (LEA)", "viridis"),
        ("frac_days_fail", "Probabilidade Diária de Falha", "plasma"),
        ("frac_days_catastrophic", "Prob. de Falha Catastrófica (f > 50%)", "inferno"),
    ]

    for metric, title, cmap in metrics:
        pivot = df.pivot_table(index="scale", columns="decay", values=metric)
        fig, ax = plt.subplots(figsize=(8.5, 6))
        im = ax.imshow(
            pivot.values,
            aspect="auto",
            origin="lower",
            cmap=cmap,
            vmin=0,
            vmax=1,
        )

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)

        ax.set_xlabel("Fator de Memória Temporal (decay)", fontweight="bold")
        ax.set_ylabel("Escala de Estresse Ambiental (scale)", fontweight="bold")
        ax.set_title(title, fontweight="bold")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.colorbar(im, ax=ax, label=title)
        fig.tight_layout()
        fig.savefig(out_dir / f"heatmap_{metric}.png", dpi=300)
        plt.close(fig)


def plot_transition_curve(df: pd.DataFrame, out_dir: Path) -> None:
    """Curva de transição de fase (scale vs. fração média falhada)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for decay in sorted(df["decay"].unique()):
        sub = df[df["decay"] == decay].sort_values("scale")
        ax.plot(
            sub["scale"],
            sub["mean_frac"],
            marker="o",
            linewidth=2,
            label=f"decay = {decay:.2f}",
        )

    ax.axhspan(0.45, 0.55, alpha=0.14, color="red", label="Zona de Criticalidade (50% Perda)")
    ax.axvspan(45, 60, alpha=0.18, color="orange", label="Regime Operacional Crítico do SIN")

    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Fator de Estresse Climático Escalonado (scale)", fontweight="bold")
    ax.set_ylabel("Fração Média da Rede Falhada", fontweight="bold")
    ax.set_title("Física de Redes: Transição de Fase no Sistema Interligado Nacional (SIN)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.4, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_dir / "transition_curve.png", dpi=300)
    plt.close(fig)


def plot_sensitivity(df: pd.DataFrame, out_dir: Path) -> None:
    """Diagrama de sensibilidade não-paramétrico (Mediana e Intervalo Interquartil P25-P75)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    g_scale = df.groupby("scale")["mean_frac"].agg(
        median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
    )
    axes[0].plot(g_scale.index, g_scale["median"], marker="o", color="#1F77B4", linewidth=2.2, label="Mediana")
    axes[0].fill_between(g_scale.index, g_scale["q25"], g_scale["q75"], color="#1F77B4", alpha=0.22, label="IQR (P25–P75)")
    axes[0].set_ylim(-0.02, 1.03)
    axes[0].set_xlabel("Intensidade do Fator de Estresse (scale)", fontweight="bold")
    axes[0].set_ylabel("Fração Média Falhada", fontweight="bold")
    axes[0].set_title("Sensibilidade ao Estresse Climático (scale)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.4, linestyle="--")

    g_decay = df.groupby("decay")["mean_frac"].agg(
        median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
    )
    axes[1].plot(g_decay.index, g_decay["median"], marker="o", color="#FF7F0E", linewidth=2.2, label="Mediana")
    axes[1].fill_between(g_decay.index, g_decay["q25"], g_decay["q75"], color="#FF7F0E", alpha=0.22, label="IQR (P25–P75)")
    axes[1].set_ylim(-0.02, 1.03)
    axes[1].set_xlabel("Fator de Retenção Climática (decay)", fontweight="bold")
    axes[1].set_ylabel("Fração Média Falhada", fontweight="bold")
    axes[1].set_title("Sensibilidade à Memória de Sobrecarga (decay)", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=9)
    axes[1].grid(alpha=0.4, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_dir / "sensitivity.png", dpi=300)
    plt.close(fig)