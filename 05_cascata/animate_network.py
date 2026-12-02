"""
Módulo 05 - Animação MP4 da Propagação de Falhas em Cascata nos Nós do SIN (1850–2100).

Layout 1920x1080:
- Esquerda: Mapa georreferenciado do SIN (43 nós e 59 linhas) colorido dinamicamente por estado:
  - Verde: Operação normal (L_i / C_i < 0.80)
  - Amarelo/Laranja: Alerta de sobrecarga (0.80 <= L_i / C_i <= 1.00)
  - Vermelho pulsante: Nó colapsado (L_i > C_i) propagando carga Motter-Lai / ERAC
- Direita Superior: Série temporal contínua (1850–2100) da fração de nós falhados f(t)
- Direita Inferior: Ranking dinâmico das Top 8 subestações/usinas mais sobrecarregadas

Uso:
    python 05_cascata/animate_network.py                    # série completa mensal (default: 5 fps)
    python 05_cascata/animate_network.py --scale 85 --decay 0.90 --fps 5
    python 05_cascata/animate_network.py --test 40          # valida rápido com 40 frames
"""
import argparse
import importlib
import importlib.util
import logging
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature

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
config_05 = _load_file("mod05_config", CURRENT_DIR / "config.py")
cascade_05 = _load_file("mod05_cascade", CURRENT_DIR / "cascade.py")

PROCESSED_STRESS_DIR = config_05.PROCESSED_STRESS_DIR
VIDEOS_DIR = config_05.VIDEOS_DIR
CONTINUOUS_SCENARIO_NAME = config_05.CONTINUOUS_SCENARIO_NAME

FRAMES_DIR = VIDEOS_DIR / "frames_network_tmp"
CACHE_DIR = VIDEOS_DIR / "cache_network_npy"

WIDTH = 1920
HEIGHT = 1080
DPI = 100
FIGSIZE = (WIDTH / DPI, HEIGHT / DPI)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _setup_brazil_map(ax) -> None:
    """Configura mapa geográfico do Brasil com estados, rios principais e fronteiras."""
    ax.set_extent([-75.0, -33.0, -34.0, 5.5], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#dceaf7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f6f4ee", zorder=0)
    ax.add_feature(cfeature.STATES.with_scale("110m"), linewidth=0.5, edgecolor="#b0b0b0", zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.9, edgecolor="#666666", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.1, edgecolor="#222222", zorder=2)

    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.4, linestyle="--", zorder=1)
    gl.top_labels = False
    gl.right_labels = False


def render_network_frame(i: int, meta: dict) -> Path:
    """Renderiza um frame completo da rede do SIN e métricas de cascata."""
    try:
        outdir = Path(meta["frames_dir"])
        fname = outdir / f"net_frame_{i:05d}.png"
        if fname.exists():
            return fname

        cache = Path(meta["cache_dir"])
        load_ratio = np.load(cache / "load_ratio.npy")[i]    # (43,)
        failed_mask = np.load(cache / "failed_mask.npy")[i]  # (43,)
        frac_series = np.load(cache / "frac_failed.npy")     # (N_frames,)
        lats = np.load(cache / "lats.npy")
        lons = np.load(cache / "lons.npy")
        caps = np.load(cache / "caps.npy")
        edges_u = np.load(cache / "edges_u.npy")
        edges_v = np.load(cache / "edges_v.npy")

        nodes = meta["nodes"]
        labels_time = meta["labels_time"]
        years_axis = np.asarray(meta["years_axis"])
        t_label = labels_time[i]
        curr_year = years_axis[i]
        frac_now = float(frac_series[i])
        n_failed_now = int(failed_mask.sum())
        regime_tag = "HISTÓRICO (1850–2014)" if curr_year < 2015.0 else "PROJEÇÃO SSP5-8.5 (2015–2100)"

        fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.15], wspace=0.14, hspace=0.26)
        fig.subplots_adjust(top=0.89, bottom=0.07, left=0.04, right=0.97)

        proj = ccrs.PlateCarree()
        ax_map = fig.add_subplot(gs[:, 0], projection=proj)
        ax_ts = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 1])

        # 1. Mapa do SIN com estado dinâmico de nós e linhas
        _setup_brazil_map(ax_map)

        for u_idx, v_idx in zip(edges_u, edges_v):
            is_broken = failed_mask[u_idx] or failed_mask[v_idx]
            is_stressed = (load_ratio[u_idx] > 0.85) or (load_ratio[v_idx] > 0.85)
            if is_broken:
                ecolor, lw, alpha, ls = "#d62728", 2.0, 0.85, "--"
            elif is_stressed:
                ecolor, lw, alpha, ls = "#ff7f0e", 1.5, 0.75, "-"
            else:
                ecolor, lw, alpha, ls = "#4a5568", 1.1, 0.55, "-"

            ax_map.plot(
                [lons[u_idx], lons[v_idx]],
                [lats[u_idx], lats[v_idx]],
                color=ecolor,
                linewidth=lw,
                alpha=alpha,
                linestyle=ls,
                transform=proj,
                zorder=3,
            )

        # Cores dos nós por estado operacional
        node_colors = []
        for idx in range(len(nodes)):
            if failed_mask[idx]:
                node_colors.append("#d62728")  # Vermelho: Colapsado
            elif load_ratio[idx] >= 0.85:
                node_colors.append("#ff7f0e")  # Laranja: Crítico / Alerta
            elif load_ratio[idx] >= 0.60:
                node_colors.append("#f1c40f")  # Amarelo: Sob estresse
            else:
                node_colors.append("#2ca02c")  # Verde: Normal

        sizes = caps * 0.55
        # Halo nos nós colapsados para destaque visual
        if np.any(failed_mask):
            ax_map.scatter(
                lons[failed_mask],
                lats[failed_mask],
                s=sizes[failed_mask] * 2.6,
                color="#ff0000",
                alpha=0.28,
                edgecolors="none",
                transform=proj,
                zorder=4,
            )

        ax_map.scatter(
            lons,
            lats,
            s=sizes,
            c=node_colors,
            edgecolors="#111111",
            linewidths=0.9,
            alpha=0.95,
            transform=proj,
            zorder=5,
        )

        # Rótulos nos hubs principais e em qualquer nó colapsado
        key_hubs = {"Itaipu", "Sao_Paulo", "Rio_de_Janeiro", "Belo_Monte", "Tucurui", "Furnas_Sub", "Brasilia", "Salvador"}
        for idx, name in enumerate(nodes):
            if failed_mask[idx] or name in key_hubs:
                ax_map.text(
                    lons[idx] + 0.45,
                    lats[idx] + 0.25,
                    name.replace("_", " "),
                    fontsize=8 if failed_mask[idx] else 7,
                    fontweight="bold",
                    color="#990000" if failed_mask[idx] else "#1a202c",
                    transform=proj,
                    zorder=6,
                )

        ax_map.set_title(
            f"Topologia SIN (43 Nós) — {t_label} | Colapsados: {n_failed_now}/43 ({frac_now*100:.1f}%)",
            fontsize=13,
            fontweight="bold",
            pad=10,
        )

        # 2. Série Temporal Contínua (1850–2100)
        ax_ts.plot(years_axis[: i + 1], frac_series[: i + 1] * 100.0, color="#d62728", lw=1.6)
        ax_ts.axvline(2015.0, color="#2b6cb0", ls="--", lw=1.2, label="Início SSP5-8.5 (2015)")
        ax_ts.axvline(curr_year, color="#111111", ls=":", lw=1.2)
        ax_ts.axhline(50.0, color="#718096", ls="-.", lw=0.9, label="Limiar Catastrófico (50%)")
        ax_ts.set_xlim(float(years_axis[0]), float(years_axis[-1]))
        ax_ts.set_ylim(0, 100)
        ax_ts.set_ylabel("Nós Falhados (%)", fontweight="bold")
        ax_ts.set_xlabel("Ano (Série Contínua 1850–2100)", fontweight="bold")
        ax_ts.set_title(f"Dinâmica de Colapso Sistêmico — Regime: {regime_tag}", fontweight="bold", fontsize=12)
        ax_ts.legend(loc="upper left", fontsize=9)
        ax_ts.grid(True, linestyle=":", alpha=0.5)

        # 3. Top 8 Nós Mais Sobrecarregados (L_i / C_i)
        top_idx = np.argsort(load_ratio)[-8:]
        top_names = [nodes[k].replace("_", " ") for k in top_idx]
        top_vals = load_ratio[top_idx] * 100.0
        bar_colors = [
            "#d62728" if failed_mask[k] else ("#ff7f0e" if load_ratio[k] >= 0.85 else "#2ca02c")
            for k in top_idx
        ]

        bars = ax_bar.barh(top_names, top_vals, color=bar_colors, edgecolor="#222222", height=0.62)
        ax_bar.axvline(100.0, color="#d62728", ls="--", lw=1.3, label="Capacidade Máxima (100%)")
        ax_bar.set_xlim(0, max(130.0, float(top_vals.max()) * 1.12))
        ax_bar.set_xlabel("Carga Efetiva / Capacidade Estrutural (%)", fontweight="bold")
        ax_bar.set_title("Top 8 Nós Críticos por Sobrecarga Instantânea", fontweight="bold", fontsize=12)
        ax_bar.legend(loc="lower right", fontsize=9)
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.5)

        for bar, val in zip(bars, top_vals):
            ax_bar.text(
                val + 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.0f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

        fig.suptitle(
            f"Simulação Contínua de Falhas em Cascata no SIN (1850–2100)  |  scale={meta['scale']}, decay={meta['decay']}",
            fontsize=16,
            fontweight="bold",
            y=0.96,
        )

        fig.savefig(fname, dpi=DPI, facecolor="white")
        plt.close(fig)
        return fname
    except Exception:
        logger.error(f"Falha no frame {i}:\n{traceback.format_exc()}")
        raise


def _encode_mp4(out_mp4: Path, fps: int) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-framerate", str(fps),
        "-i", str(FRAMES_DIR / "net_frame_%05d.png"),
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,format=yuv420p",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Animação MP4 dos nós e falhas do SIN (1850–2100)")
    parser.add_argument("--alpha", type=float, default=0.25, help="Fator de redistribuição pós-ERAC (default: 0.25)")
    parser.add_argument("--scale", type=float, default=52.0, help="Escala de estresse (default: 52.0)")
    parser.add_argument("--decay", type=float, default=0.60, help="Memória temporal (default: 0.60)")
    parser.add_argument("--step-days", type=int, default=30, help="Agregação em janela de N dias por frame (default: 30)")
    parser.add_argument("--fps", type=int, default=5, help="Frames por segundo do vídeo (default: 5)")
    parser.add_argument("--workers", type=int, default=4, help="Workers paralelos (default: 4)")
    parser.add_argument("--test", type=int, default=None, help="Renderiza apenas N frames iniciais para teste")
    parser.add_argument("--keep-frames", action="store_true", help="Mantém PNGs temporários")
    args = parser.parse_args()

    model = config_00.MODELS[0]
    net_file = PROCESSED_STRESS_DIR / f"{model}_network.graphml"
    stress_file = PROCESSED_STRESS_DIR / f"{model}_stress_{CONTINUOUS_SCENARIO_NAME}.parquet"

    if not net_file.exists() or not stress_file.exists():
        logger.error("Arquivos do Módulo 04 ausentes. Execute o Módulo 04 antes de animar.")
        return

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    G = cascade_05.load_network(net_file)
    cascade_05.apply_manual_capacity(G)
    stress_df = pd.read_parquet(stress_file)

    logger.info(
        f"Simulando cascata nodal detalhada (alpha={args.alpha}, scale={args.scale}, decay={args.decay})..."
    )
    sim = cascade_05.simulate_cascade_detailed(
        stress_df, G, alpha=args.alpha, scale=args.scale, decay=args.decay
    )

    # Agrega em janelas de `step_days` (pegando o pico de severidade na janela para não perder eventos extremos)
    step = max(1, args.step_days)
    n_days = len(sim["times"])
    n_frames_total = n_days // step
    n_render = n_frames_total if args.test is None else min(args.test, n_frames_total)

    load_ratio_frames = np.zeros((n_render, len(sim["nodes"])), dtype=np.float32)
    failed_frames = np.zeros((n_render, len(sim["nodes"])), dtype=bool)
    frac_frames = np.zeros(n_render, dtype=np.float32)
    labels_time = []
    years_axis = []

    for f in range(n_render):
        s_idx = f * step
        e_idx = min(n_days, (f + 1) * step)
        peak_offset = int(np.argmax(sim["frac_failed"][s_idx:e_idx]))
        day_idx = s_idx + peak_offset

        load_ratio_frames[f] = sim["load_ratio"][day_idx]
        failed_frames[f] = sim["failed_mask"][day_idx]
        frac_frames[f] = sim["frac_failed"][day_idx]

        t_str = str(sim["times"][day_idx])[:10]
        labels_time.append(t_str)
        y, m, d = map(int, t_str.split("-"))
        years_axis.append(y + (m - 1) / 12.0 + (d - 1) / 365.25)

    nodes = sim["nodes"]
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    lats = np.array([G.nodes[n]["lat"] for n in nodes], dtype=np.float64)
    lons = np.array([G.nodes[n]["lon"] for n in nodes], dtype=np.float64)
    caps = np.array([G.nodes[n]["capacity"] for n in nodes], dtype=np.float64)
    edges_u = np.array([node_to_idx[u] for u, _ in G.edges()], dtype=int)
    edges_v = np.array([node_to_idx[v] for _, v in G.edges()], dtype=int)

    np.save(CACHE_DIR / "load_ratio.npy", load_ratio_frames)
    np.save(CACHE_DIR / "failed_mask.npy", failed_frames)
    np.save(CACHE_DIR / "frac_failed.npy", frac_frames)
    np.save(CACHE_DIR / "lats.npy", lats)
    np.save(CACHE_DIR / "lons.npy", lons)
    np.save(CACHE_DIR / "caps.npy", caps)
    np.save(CACHE_DIR / "edges_u.npy", edges_u)
    np.save(CACHE_DIR / "edges_v.npy", edges_v)

    meta = {
        "frames_dir": str(FRAMES_DIR),
        "cache_dir": str(CACHE_DIR),
        "nodes": nodes,
        "labels_time": labels_time,
        "years_axis": years_axis,
        "scale": args.scale,
        "decay": args.decay,
    }

    logger.info(f"Renderizando {n_render} frames da rede SIN ({args.workers} workers)...")
    if args.workers <= 1:
        for i in range(n_render):
            render_network_frame(i, meta)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(render_network_frame, i, meta): i for i in range(n_render)}
            done = 0
            for fut in as_completed(futures):
                fut.result()
                done += 1
                if done % 50 == 0 or done == n_render:
                    logger.info(f"  {done}/{n_render} frames concluídos")

    out_mp4 = VIDEOS_DIR / f"sin_cascata_nos_1850_2100_s{int(args.scale)}.mp4"
    logger.info(f"Codificando vídeo MP4 em {out_mp4} a {args.fps} fps...")
    _encode_mp4(out_mp4, args.fps)
    logger.info(f"Vídeo salvo com sucesso: {out_mp4}")

    if not args.keep_frames:
        for p in FRAMES_DIR.glob("net_frame_*.png"):
            p.unlink()
        for p in CACHE_DIR.glob("*.npy"):
            p.unlink()


if __name__ == "__main__":
    main()