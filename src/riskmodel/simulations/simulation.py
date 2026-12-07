import numpy as np
from arch.univariate.base import ARCHModelResult
from numba import njit
from pandas import Index
from pyvinecopulib import Vinecop

from riskmodel.models.returns import MixedPareto


def simulation_garch(
    copula: Vinecop,
    garch_models: dict[str, ARCHModelResult],
    dist_models: dict[str, MixedPareto],
    tickers: Index,
    horizon: int,
    M: int,
) -> np.ndarray:

    sample_list = np.stack(
        [copula.sample(n=M) for _ in range(horizon)], axis=2
    )  # otrzymujemy tensor M x len(tickers) x horizon

    final_returns = np.zeros((M, len(tickers)))

    for i, ticker in enumerate(tickers):
        # Zczytywanie danych na temat modelu
        model = garch_models[ticker]

        volatility = model.model.volatility
        p = int(getattr(volatility, "p", 0))
        q = int(getattr(volatility, "q", 0))
        k = int(max(p, q))
        raw_lag = getattr(model.model, "lags", None)
        lag = 0 if raw_lag is None else int(np.array(raw_lag).max())
        eps_init = np.asarray(model.resid[-k:])
        sig2_init = np.asarray(model.conditional_volatility[-k:] ** 2)
        params = model.params
        mu = float(params.get("Const", params.get("mu", 0.0)))
        omega = float(params["omega"])
        alpha = np.array([params[f"alpha[{idx}]"] for idx in range(1, p + 1)])[::-1]
        beta = np.array([params[f"beta[{idx}]"] for idx in range(1, q + 1)])[::-1]
        phi = np.array(
            [params.get(f"{ticker}[{idx}]", 0.0) for idx in range(1, lag + 1)]
        )[::-1]
        y_init = np.asarray(model.model.y)[-lag:] if lag > 0 else np.empty(0)

        # Przepuszczenie wygenerowanych danych przez funkcję kwantylową
        dist = dist_models[ticker]
        resid = dist._ppf(sample_list[:, i, :])

        final_returns[:, i] = simulation_garch_numba(
            resid, eps_init, sig2_init, y_init, alpha, beta, phi, mu, omega
        )
        # final_returns[:, i] = simulation_garch_numba(
        #    resid, eps_init, sig2_init, alpha, beta, mu, omega
        # )

    return final_returns


@njit(cache=True)
def simulation_garch_numba(
    resid: np.ndarray,
    eps_init: np.ndarray,
    sig2_init: np.ndarray,
    y_init: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    phi: np.ndarray,
    mu: float,
    omega: float,
):

    M, horizon = resid.shape
    p = len(alpha)
    q = len(beta)
    k = max(p, q)
    lag = len(phi)

    eps_buf = np.empty(k + horizon)
    sig2_buf = np.empty(k + horizon)
    y_buf = np.empty(lag + horizon)

    simulated_returns = np.zeros(M)

    for x in range(M):
        eps_buf[:k] = eps_init
        sig2_buf[:k] = sig2_init
        y_buf[:lag] = y_init
        for y in range(horizon):
            idx = k + y
            idx_y = lag + y
            alpha_term = 0
            for i in range(p):
                alpha_term += alpha[i] * eps_buf[idx - p + i] ** 2
            beta_term = 0
            for i in range(q):
                beta_term += beta[i] * sig2_buf[idx - q + i]
            lag_term = 0
            for i in range(lag):
                lag_term += phi[i] * y_buf[idx_y - lag + i]
            sig2 = omega + alpha_term + beta_term
            eps_t = np.sqrt(sig2) * resid[x, y]
            r_t = mu + lag_term + eps_t

            sig2_buf[idx] = sig2
            eps_buf[idx] = eps_t
            y_buf[idx_y] = r_t

            simulated_returns[x] += r_t

    return simulated_returns
