import logging
from collections.abc import Generator

import numpy as np
import pandas as pd

from riskmodel.config import Config
from riskmodel.data.market_data import MarketData
from riskmodel.data.transforms import weighting
from riskmodel.main_model import main_model
from riskmodel.plot import frtb_violations_plot
from riskmodel.schemas import (
    BackMetrics,
    BackRunResult,
    BacktestResult,
    TrainTestSplit,
)
from riskmodel.stat_tests import var_tests


def _rolling_windows(
    df: pd.DataFrame, window_size: int, step: int
) -> Generator[TrainTestSplit, None, None]:
    """Creates rolling windows of the data."""
    for i in range(0, len(df) - window_size - step + 1, step):
        train = df.iloc[i : i + window_size]
        test = df.iloc[i + window_size : i + window_size + step]
        yield TrainTestSplit(train=train, test=test)


def back_run(
    data: MarketData, window_size: int, step: int, cfg: Config
) -> BackRunResult:
    """Runs the backtest on the data and returns the raw numbers of VaR, ES and actual returns."""
    i = 1
    results = {"ES": [], "VaR": [], "actual": [], "ES_quantile": []}
    for split in _rolling_windows(data.df, window_size, step):
        if i == 4:
            break
        i = i + 1
        train_data = MarketData(split.train)
        test_data = split.test
        actual_returns = (
            np.array(test_data.iloc[-1] / train_data.df.iloc[-1]).reshape(1, -1) - 1
        )
        measures = main_model(market_data=train_data, cfg=cfg).risk_measures
        weighted_returns = weighting(actual_returns, cfg.data.weights)
        portfolio_return = weighted_returns.sum()
        results["ES"].append(measures.es)
        results["VaR"].append(measures.var)
        results["actual"].append(portfolio_return)
        results["ES_quantile"].append(measures.es_quantile)

    result = BackRunResult(
        var=pd.DataFrame(results["VaR"], columns=cfg.risk_measure.var_level),
        es=pd.DataFrame(results["ES"], columns=cfg.risk_measure.es_level),
        actual=pd.Series(results["actual"]),
        es_quantile=pd.DataFrame(
            results["ES_quantile"], columns=cfg.risk_measure.es_level
        ),
    )

    return result


def back_metrics(back_data: BackRunResult, viol_window: int) -> BackMetrics:
    """Calculates empirical metrics based on backtest results."""
    var_violations_mask = back_data.var.apply(lambda x: x > back_data.actual)
    var_violations = var_violations_mask.sum()
    emp_es = back_data.es_quantile.apply(
        lambda x: back_data.actual[x > back_data.actual].mean()
    )
    rolling_violations = var_violations_mask.apply(
        lambda x: x.rolling(window=viol_window, min_periods=viol_window).sum()
    )
    var_pvals = var_tests(pd.DataFrame(var_violations).T, len(back_data.actual))
    return BackMetrics(
        var_violations=pd.DataFrame(var_violations).T,
        emp_es=pd.DataFrame(emp_es).T,
        rolling_violations=rolling_violations,
        var_pvals=var_pvals,
    )


logger = logging.getLogger(name=__name__)


def backtest(cfg: Config, data: MarketData) -> BacktestResult:
    """ "Runs the backtest and returns the results."""
    logger.info("Running backtests...")
    back_data = back_run(data, cfg.backtest.window_size, cfg.simulation.horizon, cfg)
    print(back_data)
    logger.info("Evaluating backtest results...")
    back_metrics_result = back_metrics(back_data, cfg.backtest.viol_window)
    print(back_metrics_result)

    logger.info(
        "Creating FRTB plots in case the config has 0.99 and 0.975 VaR levels, 1d simulation horizon and 250d violation window..."
    )
    if cfg.backtest.viol_window == 250 and cfg.simulation.horizon == 1:
        frtb_plots = frtb_violations_plot(
            back_metrics_result.rolling_violations, window_size=cfg.backtest.window_size
        )
        print(frtb_plots)
    else:
        frtb_plots = None

    backtest_result = BacktestResult(
        back_data=back_data,
        back_metrics_result=back_metrics_result,
        frtb_plots=frtb_plots,
    )
    return backtest_result
