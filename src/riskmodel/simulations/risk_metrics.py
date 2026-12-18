import numpy as np

from riskmodel.data.transforms import unscale, weighting
from riskmodel.schemas import RiskMeasures


def metrics(
    data: np.ndarray,
    scaling_factors: tuple,
    weights: tuple,
    es_level: tuple[float, ...],
    var_level: tuple[float, ...],
) -> RiskMeasures:
    """Unscales simulated log-returns, aggregates them into weighted portfolio simple returns, and returns VaR and ES risk measures"""

    data = unscale(data, scaling_factors)
    data = np.exp(data) - 1
    data = weighting(data, weights)
    data = np.sum(data, 1)

    var = tuple(np.percentile(data, 100 * (1 - np.array(var_level))))
    es_quantile = tuple(np.percentile(data, 100 * (1 - np.array(es_level))))
    es = tuple(np.mean(data[data <= q]) for q in es_quantile)

    return RiskMeasures(
        var=var, es=es, es_quantile=es_quantile, es_level=es_level, var_level=var_level
    )
