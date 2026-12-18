import numpy as np
from pandas import DataFrame
from scipy.stats import genpareto

from riskmodel.data.market_data import MarketData
from riskmodel.schemas import DistResult


class MixedPareto:
    """Semiparametric distribution combining an empirical histogram center with GPD tails."""

    data: np.ndarray
    q_l: float
    q_u: float
    v_l: float
    v_u: float
    bins: np.ndarray
    pdf_c: np.ndarray
    cdf_c: np.ndarray
    c_l: float
    c_u: float
    scale_l: float
    scale_u: float

    def __init__(self, data: np.typing.ArrayLike, q_l: float, q_u: float) -> None:

        # l - lower
        # u - upper
        # c - center

        if not (0 < q_l < 1) or not (0 < q_u < 1) or (q_l >= q_u):
            raise (ValueError("Incorrectly selected quantiles"))
        data = np.asarray(data, dtype=np.float64).flatten()
        data.sort()
        self.data = data
        self._fit(data, q_l, q_u)

    def _fit(self, data: np.ndarray, q_l: float, q_u: float) -> None:
        """Fits empirical center bins and GPD tail parameters for the given quantiles."""

        n = len(data)

        v_l_index = int(np.ceil(n * q_l))
        v_l = data[v_l_index - 1]

        v_u_index = int(np.floor(n * q_u))
        v_u = data[v_u_index]

        self.v_l, self.v_u = v_l, v_u

        data_l = data[:v_l_index]
        data_u = data[v_u_index:]
        data_c = data[v_l_index:v_u_index]

        q_l = v_l_index / n
        q_u = v_u_index / n
        self.q_l, self.q_u = q_l, q_u
        self.q_c = q_u - q_l

        hist, bins = np.histogram(data_c, bins="fd", density=True, range=(v_l, v_u))
        self.bins = bins
        self.pdf_c = hist
        self.cdf_c = np.concatenate([[0], np.cumsum(hist * np.diff(bins))])

        self.c_l, _, self.scale_l = genpareto.fit(v_l - data_l, floc=0)
        self.c_u, _, self.scale_u = genpareto.fit(data_u - v_u, floc=0)

    def _pdf_single(self, x: float) -> float:
        """Evaluates the PDF at a single point."""

        if x < self.v_l:
            return float(
                self.q_l * genpareto.pdf(self.v_l - x, self.c_l, 0, self.scale_l)
            )

        if x > self.v_u:
            return float(
                (1 - self.q_u) * genpareto.pdf(x - self.v_u, self.c_u, 0, self.scale_u)
            )

        if x == self.bins[-1]:
            return float(self.q_c * self.pdf_c[-1])

        idx = np.searchsorted(self.bins, x, side="right") - 1
        return float(self.q_c * self.pdf_c[idx])

    def _cdf_single(self, t: float) -> float:
        """Evaluates the CDF at a single point."""

        if t < self.v_l:
            return float(
                self.q_l * (1 - genpareto.cdf(self.v_l - t, self.c_l, 0, self.scale_l))
            )

        if t >= self.v_u:
            return float(
                self.q_u
                + (1 - self.q_u)
                * genpareto.cdf(t - self.v_u, self.c_u, 0, self.scale_u)
            )

        return float(self.q_l + self.q_c * np.interp(t, self.bins, self.cdf_c))

    def _ppf_single(self, p: float) -> float:
        """Evaluates the PPF at a single point."""

        if not (0 < p < 1):
            raise (ValueError("Probability must be in the (0;1) interval"))

        if p <= self.q_l:
            return float(
                self.v_l - genpareto.ppf(1 - p / self.q_l, self.c_l, 0, self.scale_l)
            )

        if p > self.q_u:
            return float(
                self.v_u
                + genpareto.ppf(
                    (p - self.q_u) / (1 - self.q_u), self.c_u, 0, self.scale_u
                )
            )

        p_c = (p - self.q_l) / self.q_c
        return float(np.interp(p_c, self.cdf_c, self.bins))

    def _pdf(self, x: np.typing.ArrayLike) -> np.ndarray:
        """Vectorized PDF evaluation."""

        return np.vectorize(self._pdf_single)(np.asarray(x))

    def _cdf(self, t: np.typing.ArrayLike) -> np.ndarray:
        """Vectorized CDF evaluation."""

        return np.vectorize(self._cdf_single)(np.asarray(t))

    def _ppf(self, p: np.typing.ArrayLike) -> np.ndarray:
        """Vectorized PPF evaluation."""

        return np.vectorize(self._ppf_single)(np.asarray(p))


def mixed(
    data: MarketData, q_l: tuple[float, ...], q_u: tuple[float, ...]
) -> dict[str, MixedPareto]:
    """Fits a MixedPareto distribution with the given tail quantiles to each ticker."""

    assert len(data.df.columns) == len(q_l)
    assert len(data.df.columns) == len(q_u)
    result = {}
    for i, ticker in enumerate(data.df.columns):
        result[ticker] = MixedPareto(data.df[ticker], q_l[i], q_u[i])
    return result


def get_dist_params(models: dict[str, MixedPareto]) -> DistResult:
    """Extracts fitted MixedPareto parameters for all tickers."""

    data = {
        ticker: {
            "q_l": model.q_l,
            "q_u": model.q_u,
            "v_l": model.v_l,
            "v_u": model.v_u,
            "c_l": model.c_l,
            "scale_l": model.scale_l,
            "c_u": model.c_u,
            "scale_u": model.scale_u,
        }
        for ticker, model in models.items()
    }
    return DistResult(params=DataFrame(data))
