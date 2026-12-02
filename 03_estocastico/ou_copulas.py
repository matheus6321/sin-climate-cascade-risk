"""Módulo 03 - Processo Ornstein-Uhlenbeck com tendência não-linear e incerteza paramétrica."""
import logging
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def estimate_deterministic(tas: xr.DataArray) -> xr.DataArray:
    """
    Estima m(t) = tendência quadrática secular (1 + y + y^2) + sazonalidade
    de 1º e 2º harmônicos de Fourier via OLS vetorizado.
    Garante estacionariedade real dos resíduos X(t) ao longo de 1850–2100.
    """
    years = tas.time.dt.year + (tas.time.dt.dayofyear - 1) / 365.25
    years = (years - years.mean()) / 100.0  # normalizado por século para estabilidade numérica

    doy = tas.time.dt.dayofyear
    t2pi = 2.0 * np.pi * doy / 365.25
    t4pi = 4.0 * np.pi * doy / 365.25

    A = np.vstack([
        np.ones(len(tas.time)),
        years.values,
        (years.values ** 2),
        np.sin(t2pi).values,
        np.cos(t2pi).values,
        np.sin(t4pi).values,
        np.cos(t4pi).values,
    ]).T

    shape_orig = tas.shape
    y = tas.values.reshape(len(tas.time), -1)

    valid_cols = ~np.isnan(y).any(axis=0)
    y_valid = y[:, valid_cols]

    m_flat = np.full_like(y, np.nan)
    if y_valid.shape[1] > 0:
        coefs, _, _, _ = np.linalg.lstsq(A, y_valid, rcond=None)
        m_flat[:, valid_cols] = A @ coefs

    m = m_flat.reshape(shape_orig)
    return xr.DataArray(m, coords=tas.coords, dims=tas.dims)


def fit_ou_vectorized(anomaly: np.ndarray, dt: float = 1.0) -> dict[str, np.ndarray]:
    """
    Resolve a regressão AR(1) X(t+1) = a + b*X(t) + eps sobre tensores 3D
    e estima parâmetros físicos (kappa, mu, sigma, tau) + erros padrão (se_kappa, se_sigma).
    """
    X = anomaly[:-1, :, :]
    Y = anomaly[1:, :, :]
    n_obs = np.sum(np.isfinite(X) & np.isfinite(Y), axis=0)

    mean_X = np.nanmean(X, axis=0)
    mean_Y = np.nanmean(Y, axis=0)

    dX = X - mean_X
    dY = Y - mean_Y

    var_X = np.nanmean(dX**2, axis=0)
    cov_XY = np.nanmean(dX * dY, axis=0)

    b = np.divide(cov_XY, var_X, out=np.full_like(var_X, np.nan), where=var_X > 0)
    a = mean_Y - b * mean_X

    valid = np.isfinite(b) & (b > 0.0) & (b < 1.0) & (n_obs > 10)

    kappa = np.full_like(b, np.nan)
    mu = np.full_like(b, np.nan)
    sigma = np.full_like(b, np.nan)
    tau = np.full_like(b, np.nan)
    se_kappa = np.full_like(b, np.nan)
    se_sigma = np.full_like(b, np.nan)

    kappa[valid] = -np.log(b[valid]) / dt
    mu[valid] = a[valid] / (1.0 - b[valid])
    tau[valid] = 1.0 / kappa[valid]

    resid = Y - (a + b * X)
    var_resid = np.nanvar(resid, axis=0, ddof=2)

    sigma[valid] = np.sqrt(var_resid[valid]) * np.sqrt(
        2.0 * kappa[valid] / (1.0 - b[valid] ** 2)
    )

    # Erro padrão assintótico de b no AR(1) e propagação delta para kappa e sigma
    se_b = np.sqrt(
        np.divide(var_resid, n_obs * var_X, out=np.full_like(b, np.nan), where=(n_obs > 2) & (var_X > 0))
    )
    se_kappa[valid] = se_b[valid] / (b[valid] * dt)
    se_sigma[valid] = sigma[valid] / np.sqrt(2.0 * np.maximum(n_obs[valid] - 2, 1))

    return {
        "kappa": kappa,
        "mu": mu,
        "sigma": sigma,
        "tau": tau,
        "se_kappa": se_kappa,
        "se_sigma": se_sigma,
    }


def fit_ou_grid(tas: xr.DataArray) -> xr.Dataset:
    """Ajusta o Processo de Ornstein-Uhlenbeck e incertezas paramétricas na grade espacial."""
    logger.info("  -> Estimando componente determinística não-linear m(t)...")
    m = estimate_deterministic(tas)
    anomaly = (tas - m).values

    logger.info("  -> Calculando tensores AR(1) e erros padrão do modelo estocástico OU...")
    params = fit_ou_vectorized(anomaly, dt=1.0)

    coords = {"lat": tas.lat, "lon": tas.lon}
    ds = xr.Dataset(
        {
            "kappa": (["lat", "lon"], params["kappa"]),
            "mu": (["lat", "lon"], params["mu"]),
            "sigma": (["lat", "lon"], params["sigma"]),
            "tau": (["lat", "lon"], params["tau"]),
            "se_kappa": (["lat", "lon"], params["se_kappa"]),
            "se_sigma": (["lat", "lon"], params["se_sigma"]),
        },
        coords=coords,
    )

    ds["kappa"].attrs["description"] = "Mean reversion speed (1/days)"
    ds["mu"].attrs["description"] = "Equilibrium level of anomaly (degC)"
    ds["sigma"].attrs["description"] = "Volatility of stochastic fluctuations (degC / sqrt(day))"
    ds["tau"].attrs["description"] = "Characteristic persistence time 1/kappa (days)"
    ds["se_kappa"].attrs["description"] = "Standard error of kappa estimate (1/days)"
    ds["se_sigma"].attrs["description"] = "Standard error of sigma estimate"

    return ds