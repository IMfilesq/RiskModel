from logging import getLogger

from riskmodel.config import Config
from riskmodel.data.copula import _copula, get_copula_summary
from riskmodel.data.market_data import MarketData
from riskmodel.data.transforms import log_returns
from riskmodel.models.garch import (
    garch,
    garch_selection,
    get_params,
    get_pvals,
    get_scaling,
    get_std_residuals,
)
from riskmodel.models.returns import get_dist_params, mixed
from riskmodel.plot import graphs, graphs_single
from riskmodel.schemas import (
    CopulaResult,
    FigResult,
    GarchResult,
    ModelResult,
    TestResult,
)
from riskmodel.simulations.risk_metrics import metrics
from riskmodel.simulations.simulation import simulation_garch
from riskmodel.stat_tests import het_test, multi_ac_tests, normality_tests, statio_tests

logger = getLogger(__name__)


def main_model(cfg: Config, market_data: MarketData) -> ModelResult:
    """Runs the whole garch-copula model on the data"""

    logger.info("Transforming to log returns")
    market_data.df = log_returns(market_data.df)

    weights_map = dict(zip(market_data.df.columns, cfg.data.weights))

    logger.info("Performing stationarity tests")
    logger.warning(
        "KPSS pvalues might be actually higher due to silenced warning in the test module"
    )
    statio_pvals = statio_tests(market_data.df)
    print(statio_pvals)

    logger.info("Testing autocorrelation on log returns")
    ac_pvals = multi_ac_tests(market_data.df, cfg.test.lb_max_lag)
    print(ac_pvals)

    logger.info("Performing heteroscedasticity tests")
    pre_vol_arch = het_test(market_data.df)
    print(pre_vol_arch)

    if cfg.garch.aic_garch:
        logger.info(
            f"Fitting GARCH models based on AIC (p_max={cfg.garch.p_max}, q_max={cfg.garch.q_max})"
        )
        garch_models = garch_selection(
            market_data, cfg.garch.dist, cfg.garch.p_max, cfg.garch.q_max
        )
    else:
        logger.info("Fitting user-specified GARCH models to data")
        garch_models = garch(market_data, cfg.garch.order, cfg.garch.dist)

    logger.info("Scaling factors chosen by GARCH models:")
    scaling_factors = get_scaling(garch_models)
    print(scaling_factors)

    logger.info("GARCH model param pvalues:")
    garch_pvals = get_pvals(garch_models)
    print(garch_pvals)

    logger.info("GARCH model params")
    garch_params = get_params(garch_models)
    print(garch_params)

    logger.info("Accessing GARCH models residuals")
    garch_resid = get_std_residuals(garch_models)

    logger.info("Testing stationarity on standardized GARCH residuals")
    resid_statio_pvals = statio_tests(garch_resid.df)
    print(resid_statio_pvals)

    logger.info("Testing autocorrelation on standardized GARCH residuals")
    resid_ac_pvals = multi_ac_tests(garch_resid.df, cfg.test.lb_max_lag)
    print(resid_ac_pvals)

    logger.info("Testing heteroscedasticity on standardized GARCH residuals")
    resid_arch_pvals = het_test(garch_resid.df)
    print(resid_arch_pvals)

    logger.info("Testing normality on standardized GARCH residuals")
    normality_pvals = normality_tests(garch_resid)
    print(normality_pvals)

    logger.info(
        "Fitting semi-parametric distribution with Pareto tails and a histogram-based body to data"
    )
    dist_models = mixed(garch_resid, cfg.data.q_l, cfg.data.q_u)
    dist_params = get_dist_params(dist_models)

    if cfg.plot.create:
        logger.info("Creating stacked graphs for GARCH standardized residuals")
        stacked_figs = graphs(garch_resid, dist_models)

        logger.info("Creating single graphs for GARCH standardized residuals")
        single_figs = graphs_single(garch_resid, dist_models)

        fig = FigResult(single_figs, stacked_figs)
    else:
        fig = None

    logger.info("Setting up and fitting the R-vine copula")
    copula = _copula(garch_resid, dist_models)
    print(copula)

    logger.info(
        f"Starting Monte Carlo simulations for {cfg.simulation.horizon}-day VaR and ES"
    )
    simulated_data = simulation_garch(
        copula,
        garch_models,
        dist_models,
        garch_resid.df.columns,
        cfg.simulation.horizon,
        cfg.simulation.n_sims,
    )

    logger.info("Calculating estimated VaR and ES values")
    unscaling_factors = tuple(
        scaling_factors[ticker] for ticker in garch_resid.df.columns
    )
    weights = tuple(weights_map[ticker] for ticker in garch_resid.df.columns)
    risk_measures = metrics(
        simulated_data,
        unscaling_factors,
        weights,
        cfg.risk_measure.es_level,
        cfg.risk_measure.var_level,
    )

    logger.info(
        f"Estimated VaR: {risk_measures.var}, Estimated ES: {risk_measures.es}, Estimated ES quantile: {risk_measures.es_quantile}"
    )

    result = ModelResult(
        scaling_factors=scaling_factors,
        fig=fig,
        risk_measures=risk_measures,
        garch=GarchResult(garch_pvals, garch_params),
        dist=dist_params,
        copula=CopulaResult(
            get_copula_summary(copula, list(garch_resid.df.columns)),
            copula.trunc_lvl,
            copula.loglik(),
            copula.mbicv(),
        ),
        test=TestResult(
            pre_vol_arch=pre_vol_arch,
            pre_vol_statio=statio_pvals,
            pre_vol_autocorr=ac_pvals,
            post_vol_arch=resid_arch_pvals,
            post_vol_statio=resid_statio_pvals,
            post_vol_autocorr=resid_ac_pvals,
            normality=normality_pvals,
        ),
    )

    return result
