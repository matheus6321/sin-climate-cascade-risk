# modulo_02_video.py
"""
Modulo 02 - Video de Precipitacao x Temperatura com correlacao e hazard.
Periodo: 2000-2100 (historical 2000-2014 + ssp585 2015-2100)
Cadencia: mensal (default) ou semanal (--freq semanal)
Layout: pr (esq) | painel A (meio) | tas (dir)
Saida: outputs/videos/rede_sin_2000_2100_<freq>.mp4

Uso:
    python modulo_02_video.py                       # mensal (default), FPS=5
    python modulo_02_video.py --freq semanal        # semanal, FPS=10
    python modulo_02_video.py --test 30             # so os primeiros 30 frames
    python modulo_02_video.py --workers 8           # mais paralelismo
"""
import argparse
import logging
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import imageio_ffmpeg

# -------- cartopy --------
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# -------- caminhos --------
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "cmip6"
VIDEOS_DIR = PROJECT_ROOT / "outputs" / "videos"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = VIDEOS_DIR / "frames_tmp"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = VIDEOS_DIR / "cache_npy"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# -------- parametros gerais --------
YEAR_START = 2000
YEAR_END = 2100
WIDTH = 1920
HEIGHT = 1080
DPI = 100
FIGSIZE = (WIDTH / DPI, HEIGHT / DPI)  # 19.2 x 10.8
N_INTERP = 200  # grade de plot (suave)

# -------- logging --------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# 1. Carregamento e preparo
# ============================================================
def carregar_variavel(var: str, freq: str) -> xr.Dataset:
    """
    Carrega historical + ssp585, concatena, recorta 2000-2100
    e agrega na frequencia pedida ('mensal' ou 'semanal').
    """
    f_hist = PROCESSED_DIR / f"CanESM5_{var}_historical.nc"
    f_ssp = PROCESSED_DIR / f"CanESM5_{var}_ssp585.nc"
    if not f_hist.exists() or not f_ssp.exists():
        raise FileNotFoundError(f"Faltando {f_hist} ou {f_ssp}")

    logger.info(f"Carregando {var} (historical + ssp585)...")
    ds_h = xr.open_dataset(f_hist)
    ds_s = xr.open_dataset(f_ssp)
    ds = xr.concat([ds_h, ds_s], dim="time").sortby("time")
    ds = ds.sel(time=slice(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31"))

    if float(ds.lon.max()) > 180:
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby("lon")

    ds = ds[[var]]

    if freq == "mensal":
        resample_rule = "1MS"
    elif freq == "semanal":
        resample_rule = "1W"
    else:
        raise ValueError(f"freq invalida: {freq}")

    ds_m = ds.resample(time=resample_rule).mean()
    logger.info(f"  {var}: {len(ds_m.time)} passos de tempo "
                f"({ds_m.time.values[0]} -> {ds_m.time.values[-1]})")
    return ds_m


def interpolar_para_plot(da: xr.DataArray) -> xr.DataArray:
    """Interpola cúbica para grade bem fina (visual suave)."""
    lat_f = np.linspace(float(da.lat.min()), float(da.lat.max()), N_INTERP)
    lon_f = np.linspace(float(da.lon.min()), float(da.lon.max()), N_INTERP)
    return da.interp(lat=lat_f, lon=lon_f, method="cubic")


# ============================================================
# 2. Metricas do painel A
# ============================================================
def calcular_hazard(ds_pr: xr.Dataset, ds_tas: xr.Dataset):
    p10_pr = float(ds_pr["pr"].quantile(0.10))
    p90_tas = float(ds_tas["tas"].quantile(0.90))
    logger.info(f"Limiares: pr < {p10_pr:.2f} mm/dia | tas > {p90_tas:.2f} C")
    haz_pr = (ds_pr["pr"] < p10_pr).astype(np.float32)
    haz_tas = (ds_tas["tas"] > p90_tas).astype(np.float32)
    return haz_pr, haz_tas, p10_pr, p90_tas


def calcular_correlacao_espacial(pr_mes: np.ndarray, tas_mes: np.ndarray) -> float:
    a = pr_mes.ravel().astype(np.float64)
    b = tas_mes.ravel().astype(np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    a, b = a[mask], b[mask]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ============================================================
# 3. Renderizacao de um frame (qualidade maxima)
# ============================================================
def _setup_map_axes(ax, lon_min, lon_max, lat_min, lat_max):
    """Prepara eixos cartopy com costa, fronteiras, oceano e grade."""
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN, facecolor="#cfe2f3", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f7f3e9", zorder=0)

    ax.add_feature(cfeature.STATES.with_scale("110m"),
                   linewidth=0.4, edgecolor="#999999", zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.8,
                   edgecolor="#555555", linestyle="-", zorder=6)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.1,
                   edgecolor="#111111", zorder=7)

    gl = ax.gridlines(draw_labels=True, linewidth=0.4,
                      color="gray", alpha=0.45, linestyle="--", zorder=4)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 10}
    gl.ylabel_style = {"size": 10}

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_edgecolor("#333333")


def _desenhar_mapa(fig, ax, lat, lon, data, cmap, vmin, vmax, titulo, unidade):
    """Desenha mapa com contourf suavizado (25 niveis) + contorno de costa."""
    levels = np.linspace(vmin, vmax, 25)

    cf = ax.contourf(lon, lat, data, levels=levels, cmap=cmap,
                     extend="both", transform=ccrs.PlateCarree(),
                     antialiased=True, zorder=2)

    ax.set_title(titulo, fontsize=16, fontweight="bold", pad=14)

    ticks = np.linspace(vmin, vmax, 6)
    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal",
                        pad=0.08, fraction=0.055, aspect=35,
                        ticks=ticks, extend="both")
    cbar.set_label(unidade, fontsize=11)
    cbar.ax.tick_params(labelsize=10)
    cbar.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    cbar.outline.set_linewidth(0.8)
    return cf


def _formatar_tempo(t: pd.Timestamp, freq: str) -> str:
    """Formata o tempo de acordo com a frequencia."""
    if freq == "mensal":
        return t.strftime("%Y-%m")
    elif freq == "semanal":
        return t.strftime("%Y-%m-%d")
    return t.strftime("%Y-%m")


def render_frame(i: int, meta: dict) -> Path:
    """Renderiza um frame em 1920x1080 exatos."""
    try:
        outdir = Path(meta["frames_dir"])
        fname = outdir / f"frame_{i:05d}.png"
        if fname.exists():
            return fname

        cache = Path(meta["cache_dir"])
        pr_frame = np.load(cache / f"pr_{i:05d}.npy")
        tas_frame = np.load(cache / f"tas_{i:05d}.npy")
        lat = np.load(cache / "lat.npy")
        lon = np.load(cache / "lon.npy")
        times = pd.to_datetime(meta["times"])
        r_series = np.asarray(meta["r_series"])
        frac_pr = np.asarray(meta["frac_pr"])
        frac_tas = np.asarray(meta["frac_tas"])

        r_atual = float(r_series[i])
        frac_pr_i = float(frac_pr[i])
        frac_tas_i = float(frac_tas[i])
        t_str = _formatar_tempo(times[i], meta["freq"])

        # SEM constrained_layout: controle manual para evitar sobreposicao
        fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0],
                              wspace=0.08)
        # margens manuais: top=0.88 deixa espaco pro titulo geral
        fig.subplots_adjust(top=0.88, bottom=0.08, left=0.04, right=0.98)

        proj = ccrs.PlateCarree()
        ax_pr = fig.add_subplot(gs[0, 0], projection=proj)
        ax_mid = fig.add_subplot(gs[0, 1])
        ax_tas = fig.add_subplot(gs[0, 2], projection=proj)

        lon_min, lon_max = float(lon.min()), float(lon.max())
        lat_min, lat_max = float(lat.min()), float(lat.max())

        _setup_map_axes(ax_pr, lon_min, lon_max, lat_min, lat_max)
        _setup_map_axes(ax_tas, lon_min, lon_max, lat_min, lat_max)

        _desenhar_mapa(fig, ax_pr, lat, lon, pr_frame, "Blues",
                       meta["vmin_pr"], meta["vmax_pr"],
                       f"Precipitacao — {t_str}", "mm/dia")

        _desenhar_mapa(fig, ax_tas, lat, lon, tas_frame, "RdBu_r",
                       meta["vmin_tas"], meta["vmax_tas"],
                       f"Temperatura — {t_str}", "°C")

        # ============================================
        # PAINEL CENTRAL
        # ============================================
        ax_mid.set_axis_off()

        ax_mid.text(0.50, 0.99, "Correlacao espacial  pr × tas",
                    transform=ax_mid.transAxes, fontsize=17,
                    fontweight="bold", ha="center", va="top")

        txt = "nan" if not np.isfinite(r_atual) else f"{r_atual:+.3f}"
        cor_r = "#1f77b4" if (not np.isfinite(r_atual) or r_atual >= 0) else "#d62728"
        ax_mid.text(0.50, 0.88, txt, transform=ax_mid.transAxes,
                    fontsize=58, fontweight="bold", ha="center", va="center",
                    color=cor_r)
        ax_mid.text(0.50, 0.79, "r(t)  —  Pearson entre os mapas",
                    transform=ax_mid.transAxes, fontsize=11,
                    ha="center", va="center", color="#555555")

        ax_line = ax_mid.inset_axes([0.10, 0.48, 0.82, 0.22])
        ax_line.plot(times[:i + 1], r_series[:i + 1],
                     color="#1f77b4", lw=1.3, solid_capstyle="round", zorder=3)
        ax_line.axhline(0, color="gray", lw=0.7, ls="--", zorder=1)
        ax_line.axvline(times[i], color="#d62728", lw=1.2, alpha=0.8, zorder=2)
        ax_line.set_xlim(times[0], times[-1])
        ax_line.set_ylim(-1.0, 1.0)
        ax_line.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax_line.set_ylabel("r", fontsize=10, labelpad=2)
        ax_line.tick_params(labelsize=8)
        ax_line.xaxis.set_major_locator(mdates.YearLocator(20))
        ax_line.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_line.yaxis.grid(True, linestyle=":", alpha=0.4, zorder=0)
        ax_line.xaxis.grid(False)
        for s in ["top", "right"]:
            ax_line.spines[s].set_visible(False)

        ax_bar = ax_mid.inset_axes([0.10, 0.12, 0.82, 0.26])
        y = [0.75, 0.25]
        vals = [frac_tas_i, frac_pr_i]
        colors = ["#d62728", "#1f77b4"]
        labels = ["Calor  (tas > p90)", "Seca  (pr < p10)"]
        bars = ax_bar.barh(y, vals, color=colors, height=0.35,
                           edgecolor="black", lw=0.6, zorder=3)
        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(labels, fontsize=10)
        ax_bar.set_xlim(0, 100)
        ax_bar.set_xlabel("% de pixels em hazard no periodo", fontsize=10)
        ax_bar.tick_params(labelsize=9)
        ax_bar.xaxis.grid(True, linestyle=":", alpha=0.4, zorder=0)
        ax_bar.yaxis.grid(False)
        for b, v in zip(bars, vals):
            ax_bar.text(min(v + 2, 92), b.get_y() + b.get_height() / 2,
                        f"{v:.1f}%", va="center", fontsize=10,
                        fontweight="bold", zorder=4)
        for s in ["top", "right"]:
            ax_bar.spines[s].set_visible(False)

        fig.suptitle(
            f"Risco Climatico — Brasil  |  CanESM5  |  {meta['freq']}  |  2000–2100",
            fontsize=18, fontweight="bold",
            x=0.5, y=0.96, ha="center", va="top",
        )

        fig.savefig(fname, dpi=DPI, facecolor="white")
        plt.close(fig)
        return fname
    except Exception:
        logger.error(f"Falha no frame {i}:\n{traceback.format_exc()}")
        raise


# ============================================================
# 4. Cache + orquestracao
# ============================================================
def preparar_cache(pr_arr, tas_arr, lat, lon, r_series, frac_pr, frac_tas):
    logger.info(f"Salvando cache em {CACHE_DIR}...")
    n = pr_arr.shape[0]
    for i in range(n):
        np.save(CACHE_DIR / f"pr_{i:05d}.npy", pr_arr[i].astype(np.float32))
        np.save(CACHE_DIR / f"tas_{i:05d}.npy", tas_arr[i].astype(np.float32))
    np.save(CACHE_DIR / "lat.npy", lat)
    np.save(CACHE_DIR / "lon.npy", lon)
    np.save(CACHE_DIR / "r_series.npy", r_series)
    np.save(CACHE_DIR / "frac_pr.npy", frac_pr)
    np.save(CACHE_DIR / "frac_tas.npy", frac_tas)
    logger.info("Cache salvo.")


def limpar_cache_e_frames():
    for p in CACHE_DIR.glob("*.npy"):
        p.unlink()
    try:
        CACHE_DIR.rmdir()
    except OSError:
        pass
    for p in FRAMES_DIR.glob("frame_*.png"):
        p.unlink()
    try:
        FRAMES_DIR.rmdir()
    except OSError:
        pass


def codificar_mp4(out_mp4: Path, fps: int):
    """Codifica PNGs em mp4 1920x1080."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-framerate", str(fps),
        "-i", str(FRAMES_DIR / "frame_%05d.png"),
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,format=yuv420p",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    logger.info(f"ffmpeg: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main(args):
    freq = args.freq
    fps = args.fps if args.fps is not None else (5 if freq == "mensal" else 10)

    logger.info("=" * 64)
    logger.info(f"Modulo 02 — Video pr × tas ({freq}, {fps} fps)")
    logger.info("=" * 64)

    # ---- pre-baixar shapefiles do cartopy ----
    logger.info("Pre-baixando shapefiles do cartopy (uma vez)...")
    try:
        import cartopy.io.shapereader as shpreader
        for cat, name in [
            ("physical", "land"),
            ("physical", "ocean"),
            ("physical", "coastline"),
            ("cultural", "admin_0_boundary_lines_land"),
            ("cultural", "admin_1_states_provinces_lines"),
        ]:
            try:
                shpreader.natural_earth(resolution="110m",
                                        category=cat, name=name)
            except Exception as e:
                logger.warning(f"  shapefile {cat}/{name}: {e}")
    except Exception as e:
        logger.warning(f"Pre-download de shapefiles falhou: {e}")

    ds_pr = carregar_variavel("pr", freq)
    ds_tas = carregar_variavel("tas", freq)
    ds_pr, ds_tas = xr.align(ds_pr, ds_tas, join="inner")
    logger.info(f"Alinhados: {len(ds_pr.time)} passos de tempo em comum")

    haz_pr, haz_tas, p10_pr, p90_tas = calcular_hazard(ds_pr, ds_tas)

    times = pd.to_datetime(ds_pr.time.values)
    n_total = len(times)
    n_render = n_total if args.test is None else min(args.test, n_total)
    logger.info(f"Vou renderizar {n_render} de {n_total} passos")

    pr_plot = interpolar_para_plot(ds_pr["pr"])
    tas_plot = interpolar_para_plot(ds_tas["tas"])
    lat_p = pr_plot.lat.values.astype(np.float64)
    lon_p = pr_plot.lon.values.astype(np.float64)
    pr_arr = pr_plot.values.astype(np.float32)
    tas_arr = tas_plot.values.astype(np.float32)
    logger.info(f"Grade de plot: {pr_arr.shape}")

    vmin_pr, vmax_pr = (float(np.nanpercentile(pr_arr, 1)),
                        float(np.nanpercentile(pr_arr, 99)))
    vmin_tas, vmax_tas = (float(np.nanpercentile(tas_arr, 1)),
                          float(np.nanpercentile(tas_arr, 99)))
    logger.info(f"Limites de cor: pr=({vmin_pr:.2f},{vmax_pr:.2f}) "
                f"tas=({vmin_tas:.2f},{vmax_tas:.2f})")

    logger.info("Calculando r(t) e fracoes de hazard...")
    r_series = np.full(n_total, np.nan)
    frac_pr = np.zeros(n_total)
    frac_tas = np.zeros(n_total)
    for k in range(n_total):
        r_series[k] = calcular_correlacao_espacial(
            ds_pr["pr"].isel(time=k).values,
            ds_tas["tas"].isel(time=k).values,
        )
        frac_pr[k] = 100.0 * float(haz_pr.isel(time=k).mean())
        frac_tas[k] = 100.0 * float(haz_tas.isel(time=k).mean())

    preparar_cache(
        pr_arr[:n_render], tas_arr[:n_render], lat_p, lon_p,
        r_series[:n_render], frac_pr[:n_render], frac_tas[:n_render],
    )

    meta = {
        "frames_dir": str(FRAMES_DIR),
        "cache_dir": str(CACHE_DIR),
        "times": list(times[:n_render]),
        "r_series": r_series[:n_render].tolist(),
        "frac_pr": frac_pr[:n_render].tolist(),
        "frac_tas": frac_tas[:n_render].tolist(),
        "vmin_pr": vmin_pr, "vmax_pr": vmax_pr,
        "vmin_tas": vmin_tas, "vmax_tas": vmax_tas,
        "freq": freq,
    }

    logger.info(f"Renderizando {n_render} frames com {args.workers} workers...")
    if args.workers <= 1:
        for i in range(n_render):
            render_frame(i, meta)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(render_frame, i, meta): i for i in range(n_render)}
            done = 0
            for f in as_completed(futures):
                f.result()
                done += 1
                if done % 50 == 0 or done == n_render:
                    logger.info(f"  {done}/{n_render} frames")

    n_png = len(list(FRAMES_DIR.glob("frame_*.png")))
    logger.info(f"Frames renderizados: {n_png}")
    if n_png == 0:
        raise RuntimeError("Nenhum frame gerado — abortando.")

    if args.test is not None:
        out_mp4 = VIDEOS_DIR / f"teste_{freq}_{n_render}frames.mp4"
    else:
        out_mp4 = VIDEOS_DIR / f"rede_sin_2000_2100_{freq}.mp4"

    logger.info(f"Codificando mp4 em {out_mp4} (FPS={fps})...")
    codificar_mp4(out_mp4, fps)
    logger.info(f"Video salvo: {out_mp4}")

    if not args.keep_frames:
        limpar_cache_e_frames()
        logger.info("Frames e cache removidos.")
    else:
        logger.info(f"Frames mantidos em {FRAMES_DIR}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4,
                   help="Numero de processos paralelos (default: 4)")
    p.add_argument("--freq", choices=["mensal", "semanal"], default="semanal",
                   help="Cadencia temporal (default: semanal)")
    p.add_argument("--fps", type=int, default=None,
                   help="FPS do video (default: 5 mensal / 5 semanal)")
    p.add_argument("--test", type=int, default=None,
                   help="Renderiza so os N primeiros frames (validacao rapida)")
    p.add_argument("--keep-frames", action="store_true",
                   help="Nao apagar frames PNG nem cache depois de gerar o mp4")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)