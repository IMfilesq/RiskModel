from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class StatioResult:
    """Stores pvalues of the stationatity tests"""

    kpss: float
    adf: float
    pp: float


@dataclass(frozen=True)
class TrainTestSplit:
    """Stores the train-test split of the data"""

    train: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class BackMetrics:
    """Stores the results of the empirical_metrics"""

    var_violations: pd.DataFrame
    rolling_violations: pd.DataFrame
    emp_es: pd.DataFrame
    var_pvals: pd.DataFrame


@dataclass(frozen=True)
class RiskMeasures:
    """Stores the results of risk measure calculations"""

    var: tuple[float, ...]
    es: tuple[float, ...]
    es_quantile: tuple[float, ...]
    es_level: tuple[float, ...]
    var_level: tuple[float, ...]


@dataclass(frozen=True)
class FRTBResults:
    """Stores the results of FRTB backtest"""

    mean_exc_975: float
    mean_exc_99: float
    failed_windows_975: int
    failed_windows_99: int


@dataclass(frozen=True)
class TestResult:
    """Stores pre- and post-volatility diagnostic and normality test results"""

    pre_vol_arch: pd.DataFrame
    pre_vol_statio: pd.DataFrame
    pre_vol_autocorr: pd.DataFrame
    post_vol_arch: pd.DataFrame
    post_vol_statio: pd.DataFrame
    post_vol_autocorr: pd.DataFrame
    normality: pd.DataFrame


@dataclass(frozen=True)
class GarchResult:
    """Stores fitted GARCH parameter estimates and p-values"""

    pvals: pd.DataFrame
    coefs: pd.DataFrame


@dataclass(frozen=True)
class DistResult:
    """Stores fitted MixedPareto parameters"""

    params: pd.DataFrame


@dataclass(frozen=True)
class SingleFigResult:
    """Stores individual histogram, PPF, CDF, and PDF plots per ticker"""

    hist: dict[str, Figure]
    quantile: dict[str, Figure]
    dist: dict[str, Figure]
    density: dict[str, Figure]


@dataclass(frozen=True)
class FigResult:
    """Stores individual and stacked diagnostic plots per ticker"""

    single: SingleFigResult
    multi: dict[str, Figure]


@dataclass(frozen=True)
class CopulaResult:
    """Stores fitted R-vine copula tree sctructure and parameters"""

    summary: pd.DataFrame
    trunc_lvl: int
    loglik: float
    mbicv: float


@dataclass(frozen=True)
class ModelResult:
    """Stores all the data from a riskmodel run"""

    scaling_factors: dict[str, float]
    fig: FigResult | None
    risk_measures: RiskMeasures
    garch: GarchResult
    dist: DistResult
    copula: CopulaResult
    test: TestResult


@dataclass(frozen=True)
class BackRunResult:
    """Stores VaR, ES, ES quantiles, and actual returns from a backtest run"""

    var: pd.DataFrame
    es: pd.DataFrame
    es_quantile: pd.DataFrame
    actual: pd.Series


@dataclass
class FrtbPlots:
    """Stores FRTB rolling exceptions plots for 99% and 97.5% VaR levels"""

    plt099: Figure
    plt0975: Figure


@dataclass
class BacktestResult:
    """Stores all the data, metrics, and plots from a backtest run"""

    back_data: BackRunResult
    back_metrics_result: BackMetrics
    frtb_plots: FrtbPlots | None
