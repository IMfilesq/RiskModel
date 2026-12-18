import numpy as np
import pyvinecopulib as pv
from pandas import DataFrame

from riskmodel.data.market_data import MarketData
from riskmodel.models.returns import MixedPareto


def _copula(data: MarketData, dist: dict[str, MixedPareto]) -> pv.Vinecop:
    """Transforms standardized residuals to pseudo-observations via marginal CDFs and returns a fitted R-vine copula."""

    residuals_df = data.df
    u_data = np.zeros_like(residuals_df, dtype=float)

    for i, ticker in enumerate(residuals_df.columns):
        x = residuals_df[ticker].to_numpy()
        dist_single = dist[ticker]
        u_data[:, i] = dist_single._cdf(x)  # type: ignore[attr-defined]

    # Clip pseudo-observations away from exact 0.0 and 1.0
    u_data = np.clip(u_data, 1e-10, 1.0 - 1e-10)

    controls = pv.FitControlsVinecop(
        family_set=[
            pv.BicopFamily.gaussian,
            pv.BicopFamily.student,
            pv.BicopFamily.gumbel,
            pv.BicopFamily.bb1,
            pv.BicopFamily.indep,
        ],
        selection_criterion="mbic",
        threshold=0.05,
        select_trunc_lvl=True,
    )
    copula = pv.Vinecop.from_data(u_data, controls=controls)

    return copula


def get_copula_summary(copula: pv.Vinecop, tickers: list[str]) -> DataFrame:
    """Returns a summary DataFrame of the fitted R-vine copula."""

    rows = []
    order = copula.order
    struct_array = copula.get_struct_array()
    d = len(tickers)

    for tree in range(copula.trunc_lvl):
        for edge in range(d - 1 - tree):
            bicop = copula.get_pair_copula(tree, edge)

            v1 = tickers[order[edge] - 1]
            v2 = tickers[int(struct_array[tree][edge]) - 1]
            cond = [tickers[int(struct_array[i][edge]) - 1] for i in range(tree)]
            params = bicop.parameters.flatten()

            rows.append(
                {
                    "tree": tree + 1,
                    "edge": edge + 1,
                    "tickers": f"{v1} - {v2}",
                    "conditioning": ", ".join(cond) if cond else None,
                    "family": bicop.family.name,
                    "rotation": bicop.rotation,
                    "tau": float(copula.get_tau(tree, edge)),
                    "param_1": float(params[0]) if len(params) >= 1 else None,
                    "param_2": float(params[1]) if len(params) >= 2 else None,
                    "bic": float(bicop.bic()),
                }
            )

    return DataFrame(rows)
