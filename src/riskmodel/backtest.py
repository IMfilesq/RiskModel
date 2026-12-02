from collections.abc import Generator
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig

from riskmodel.config import Config
from riskmodel.data.market_data import MarketData
from riskmodel.data.transforms import weighting
from riskmodel.main_model import main_model
from riskmodel.plot import frtb_violations_plot
from riskmodel.schemas import EmpiricalMetrics, FRTBResults, TrainTestSplit


def _rolling_windows(
    df: pd.DataFrame, window_size: int, step: int
) -> Generator[TrainTestSplit, None, None]:
    """Creates rolling windows of the data."""
    for i in range(0, len(df) - window_size - step + 1, step):
        train = df.iloc[i : i + window_size]
        test = df.iloc[i + window_size : i + window_size + step]
        yield TrainTestSplit(train=train, test=test)


def back_metrics(
    data: MarketData, window_size: int, step: int, cfg: Config
) -> pd.DataFrame:
    """Calculates and saves backtest metrics for rolling windows of the data."""
    base_path = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = base_path / "backtests"

    plots_dir.mkdir(parents=True, exist_ok=True)

    results = {"ES": [], "VaR": [], "actual": [], "ES_quantile": []}
    for split in _rolling_windows(data.df, window_size, step):
        train_data = MarketData(split.train)
        test_data = split.test
        actual_returns = (
            np.array(test_data.iloc[-1] / train_data.df.iloc[-1]).reshape(1, -1) - 1
        )
        measures = main_model(market_data=train_data, cfg=cfg)
        weighted_returns = weighting(actual_returns, cfg.data.weights)
        portfolio_return = weighted_returns.sum()
        results["ES"].append(measures.es)
        results["VaR"].append(measures.var)
        results["actual"].append(portfolio_return)
        results["ES_quantile"].append(measures.es_quantile)

    file_path = plots_dir / "backtests_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(file_path, index=False)

    return pd.DataFrame(results)


def empirical_metrics(back_metrics: pd.DataFrame) -> EmpiricalMetrics:
    """Calculates empirical metrics based on backtest results."""
    var_violations = (back_metrics["actual"] < back_metrics["VaR"]).sum()
    emp_es = back_metrics[back_metrics["actual"] < back_metrics["ES_quantile"]][
        "actual"
    ].mean()
    return EmpiricalMetrics(var_violations=var_violations, emp_es=emp_es)


def frtb_backtest(data: MarketData, cfg: Config) -> pd.DataFrame:
    """Calculates daily FRTB VaR backtest metrics for 1000-day rolling windows of the data."""
    base_path = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = base_path / "backtests"

    plots_dir.mkdir(parents=True, exist_ok=True)

    results = {"VaR_97.5": [], "VaR_99": [], "actual": []}
    for split in _rolling_windows(data.df, 1000, 1):
        train_data = MarketData(split.train)
        test_data = split.test
        actual_returns = (
            np.array(test_data.iloc[-1] / train_data.df.iloc[-1]).reshape(1, -1) - 1
        )
        measures = main_model(market_data=train_data, cfg=cfg)
        weighted_returns = weighting(actual_returns, cfg.data.weights)
        portfolio_return = weighted_returns.sum()
        results["VaR_97.5"].append(measures.var)
        results["VaR_99"].append(measures.es_quantile)
        results["actual"].append(portfolio_return)

    file_path = plots_dir / "FRTB_backtests_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(file_path, index=False)

    return pd.DataFrame(results)


def frtb_metrics(back_metrics: pd.DataFrame) -> FRTBResults:

    back_metrics["97.5_violations"] = back_metrics["actual"] < back_metrics["VaR_97.5"]
    back_metrics["99_violations"] = back_metrics["actual"] < back_metrics["VaR_99"]
    back_metrics["97.5_250d_sum"] = (
        back_metrics["97.5_violations"].rolling(window=250, min_periods=250).sum()
    )
    back_metrics["99_250d_sum"] = (
        back_metrics["99_violations"].rolling(window=250, min_periods=250).sum()
    )

    n = len(back_metrics.dropna())
    print("Proportions of backtesting zones for Var99%:")
    print(f"- Green: {(back_metrics['99_250d_sum'] <= 4).sum() / n}")
    print(f"- Amber: {(back_metrics['99_250d_sum'].between(5, 9)).sum() / n}")
    print(f"- Red: {(back_metrics['99_250d_sum'] >= 10).sum() / n}")

    frtb_violations_plot(back_metrics)

    mean_exc_975 = back_metrics["97.5_250d_sum"].mean()
    mean_exc_99 = back_metrics["99_250d_sum"].mean()

    failed_windows_975 = (back_metrics["97.5_250d_sum"] > 30).sum()
    failed_windows_99 = (back_metrics["99_250d_sum"] > 12).sum()

    return FRTBResults(
        mean_exc_975=mean_exc_975,
        mean_exc_99=mean_exc_99,
        failed_windows_975=failed_windows_975,
        failed_windows_99=failed_windows_99,
    )
