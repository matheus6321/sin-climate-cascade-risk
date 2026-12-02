"""Módulo 05 - Varredura paramétrica calibrada para a física realista do SIN (ERAC + margem térmica)."""
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def run_sweep(stress_df, G, simulate_fn, scales=None, decays=None, sample_days=4000) -> pd.DataFrame:
    """Realiza Grid Search sobre (scale, decay) na faixa subcrítica a supercrítica do SIN."""
    if scales is None:
        scales = [15, 25, 35, 45, 55, 70, 85, 100, 125, 150, 180]
    if decays is None:
        decays = [0.20, 0.35, 0.50, 0.60, 0.70, 0.80]

    stress_window = stress_df.iloc[-sample_days:]
    results = []
    total = len(scales) * len(decays)

    logger.info(f"Rodando superfície de parâmetros: {total} combinações na termodinâmica da rede...")

    count = 0
    PHYSICAL_ALPHA = 0.25

    for scale in scales:
        for decay in decays:
            count += 1
            res = simulate_fn(stress_window, G, alpha=PHYSICAL_ALPHA, scale=scale, decay=decay)
            ff = res["frac_failed"]

            results.append({
                "scale": scale,
                "decay": decay,
                "alpha": PHYSICAL_ALPHA,
                "mean_frac": float(ff.mean()),
                "std_frac": float(ff.std()),
                "max_frac": float(ff.max()),
                "frac_days_fail": float((ff > 0).mean()),
                "frac_days_catastrophic": float((ff > 0.5).mean()),
            })

            if count % 15 == 0 or count == total:
                logger.info(f"  [{count}/{total}] Combinações computadas...")

    return pd.DataFrame(results)