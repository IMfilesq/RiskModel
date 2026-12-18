import warnings
from logging import getLogger

import pandas as pd
from arch.unitroot import PhillipsPerron
from scipy import stats
from scipy.stats import binomtest
from statsmodels.stats.diagnostic import LMTestResult, acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from riskmodel.data.market_data import MarketData
from riskmodel.schemas import StatioResult

warnings.simplefilter("ignore", category=InterpolationWarning)

logger = getLogger(__name__)


def _statio_tests(data: pd.Series) -> StatioResult:
    """Returns KPSS, ADF, and Phillips-Perron stationarity test p-values for a single series"""

    warnings.simplefilter("ignore", category=InterpolationWarning)
    adf = adfuller(data, result_object=False)
    kp = kpss(data, result_object=False)
    pp = PhillipsPerron(data)

    return StatioResult(kp[1], adf[1], pp.pvalue)


def statio_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Returns a DataFrame of ADF, KPSS, and Phillips-Perron stationarity test p-values for each ticker"""

    store = {}
    for ticker in data.columns:
        pvals = _statio_tests(data[ticker])
        store[ticker] = [pvals.adf, pvals.kpss, pvals.pp]
    index = ["ADF", "KPSS", "PP"]

    return pd.DataFrame(store, index=index)


def multi_ac_tests(data: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Returns a DataFrame of Ljung-Box autocorrelation test p-values up to the given number of lags for each ticker"""

    store = {}
    for ticker in data.columns:
        store[ticker] = list(acorr_ljungbox(data[ticker], lags=lags)["lb_pvalue"])
    index = [f"LB lag = {i + 1}" for i in range(lags)]
    return pd.DataFrame(store, index=index)


def het_test(data: pd.DataFrame) -> pd.DataFrame:
    """Returns a DataFrame of Engle's ARCH heteroskedasticity test p-values (F-test and Lagrange multiplier) for each ticker"""

    store = {}
    for ticker in data.columns:
        test_result = het_arch(data[ticker], result_object=True)
        if not isinstance(test_result, LMTestResult):
            raise TypeError("Wrong type of the het_arch function return value")
        store[ticker] = [test_result.fpval, test_result.lmpval]
    index = ["F-pval", "Lag-pval"]
    return pd.DataFrame(store, index=index)


def normality_tests(data: MarketData) -> pd.DataFrame:
    """Returns a DataFrame of Jarque-Bera and Shapiro-Wilk test p-values, skewness and kurtosis for each ticker"""

    store = {}
    for ticker in data.df.columns:
        _, JB_pval, skew, kurt = jarque_bera(data.df[ticker])
        _, SW_pval = stats.shapiro(data.df[ticker])
        store[ticker] = [JB_pval, SW_pval, skew, kurt]

    index = ["JB_pval", "SW_pval", "skewness", "kurtosis"]

    return pd.DataFrame(store, index=index)


def var_tests(var_violations: pd.DataFrame, n_runs: int) -> pd.DataFrame:
    """Returns the pvalues of binom test, with H0 that the VaR violations suggest that our nominal VaR is correct"""

    result = {}
    for level in var_violations.columns:
        if var_violations[level][0]:
            result[level] = [
                binomtest(
                    var_violations[level][0],
                    n=n_runs,
                    p=1 - float(level),
                    alternative="two-sided",
                ).pvalue
            ]
        else:
            logger.warning(
                f"No VaR violations for level {level}, returning pvalue of 1.0"
            )
            result[level] = [1.0]
    return pd.DataFrame(result)
