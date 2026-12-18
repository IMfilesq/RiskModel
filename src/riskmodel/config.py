from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hydra.core.config_store import ConfigStore


@dataclass
class GARCHConfig:
    """Configuration for per-asset GARCH volatility models."""

    order: Any = (
        (1, 0, 1, 0),
        (1, 0, 1, 0),
        (1, 0, 1, 0),
        (1, 0, 1, 0),
        (1, 0, 1, 0),
        (1, 0, 1, 0),
        (1, 0, 1, 0),
    )  # Tuples of (p, o, q, ar) for each asset; the 4th value sets the AR order
    aic_garch: bool = False  # Enable automatic AIC-based GARCH order selection
    dist: str = "normal"  # Assumed error distribution for GARCH residuals
    p_max: int = 5  # Maximum ARCH order p considered during AIC selection
    q_max: int = 5  # Maximum GARCH order q considered during AIC selection


@dataclass
class TestConfig:
    """Settings for residual and model diagnostic tests."""

    lb_max_lag: int = 3  # Maximum lag used in the Ljung-Box autocorrelation test


@dataclass()
class DataConfig:
    """Market data sourcing, date ranges, and portfolio weight settings."""

    window_size: int = 1000  # Number of most recent days used for model calibration
    use_stooq: bool = True  # Use Stooq when True; fall back to Tiingo when False
    start_date: str = "2010-07-19"  # Start date when building price_data.csv
    end_date: str = "2026-11-09"  # End date when building price_data.csv
    file_path: Path = Path(
        "data/price_data.csv"
    )  # Output path for combined returns data
    crypto_tickers: tuple[str, ...] = (
        "btcusd",
    )  # Cryptocurrency tickers to include in modelling
    oth_tickers: tuple[str, ...] = (
        "GLD",
        "SPY",
        "QQQ",
        "TLT",
        "XLP",
        "XLV",
    )  # Non-crypto tickers to include in modelling
    q_l: tuple[float, ...] = (
        0.05,
        0.05,
        0.05,
        0.05,
        0.05,
        0.05,
        0.05,
    )  # Lower GPD tail quantile threshold
    q_u: tuple[float, ...] = (
        0.95,
        0.95,
        0.95,
        0.95,
        0.95,
        0.95,
        0.95,
    )  # Upper GPD tail quantile threshold
    weights: tuple[float, ...] = (
        1 / 7,
        1 / 7,
        1 / 7,
        1 / 7,
        1 / 7,
        1 / 7,
        1 / 7,
    )  # Portfolio asset weights


@dataclass()
class SimulationConfig:
    """Monte Carlo simulation settings for risk estimation."""

    horizon: int = 10  # Forecast horizon for risk measures (in days)
    n_sims: int = 10000  # Number of simulated paths used to infer risk measures


@dataclass()
class PlotConfig:
    """Diagnostic plotting options."""

    create: bool = (
        True  # Generate standardized residual plots (discouraged for backtests)
    )


@dataclass()
class BacktestConfig:
    """Walk-forward backtesting parameters."""

    viol_window: int = 250  # Rolling window length (in days) for VaR violations
    window_size: int = (
        1000  # Rolling calibration window length (in days) during backtests
    )
    #  Default FRTB backtesting parameters: 250 days for the violation window
    #  and 1000 days for the calibration window


@dataclass()
class RiskMeasureConfig:
    """Confidence levels for portfolio tail-risk metrics."""

    es_level: tuple[float, ...] = (
        0.975,
        0.99,
    )  # Confidence levels for Expected Shortfall
    var_level: tuple[float, ...] = (0.975, 0.99)  # Confidence levels for Value at Risk


@dataclass
class Config:
    """Root application configuration registered in Hydra's ConfigStore."""

    data: DataConfig = field(default_factory=DataConfig)
    garch: GARCHConfig = field(default_factory=GARCHConfig)
    test: TestConfig = field(default_factory=TestConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    risk_measure: RiskMeasureConfig = field(default_factory=RiskMeasureConfig)


cs = ConfigStore.instance()
cs.store(name="config", node=Config)
