from logging import getLogger

import hydra
from omegaconf import OmegaConf
from scipy.stats import binomtest

from riskmodel.backtest import (
    back_metrics,
    empirical_metrics,
    frtb_backtest,
    frtb_metrics,
)
from riskmodel.config import Config
from riskmodel.data.load import load_price_data
from riskmodel.data.market_data import MarketData
from riskmodel.data.stooq import write_stooq_data
from riskmodel.data.tiingo import write_tiingo_data
from riskmodel.main_model import main_model

logger = getLogger(__name__)


@hydra.main(version_base=None, config_name="config")
def main(omega_cfg: Config):
    cfg: Config = OmegaConf.to_object(omega_cfg)  # type: ignore[assignment]

    logger.info("Downloading the price data in case the file is missing...")
    if cfg.data.use_stooq:
        write_stooq_data(cfg.data)
    else:
        write_tiingo_data(cfg.data)

    logger.info("Loading price data...")
    data = load_price_data(cfg.data.file_path)

    logger.info("Running the main model on the entire dataset...")
    main_model(cfg, MarketData(data))

    if cfg.backtest.run:
        cfg.plot.create_plots = False
        logger.info("Running backtests...")
        bm = back_metrics(
            MarketData(data), cfg.data.window_size, cfg.simulation.horizon, cfg
        )
        print(bm)
        logger.info("Evaluating backtest results...")
        em = empirical_metrics(bm)
        print(em)
        t = binomtest(
            em.var_violations,
            n=len(bm),
            p=1 - cfg.risk_measure.var_level,
            alternative="two-sided",
        )
        logger.info(
            f"P-value with H0 that VaR is {cfg.risk_measure.var_level}: {t.pvalue}"
        )
        print(t.pvalue)

    if cfg.backtest.run_frtb:
        cfg.risk_measure.es_level = 0.99
        cfg.risk_measure.var_level = 0.975
        cfg.simulation.horizon = 1
        cfg.plot.create_plots = False
        logger.info("Running backtests in accordance with the FRTB standard..")
        bm = frtb_backtest(MarketData(data), cfg)
        print(bm)
        logger.info("Evaluating FRTB backtest results...")
        em = frtb_metrics(bm)

        print(
            f"VaR 97.5% — 250d rolling mean exceptions: {em.mean_exc_975} (expected: 6.25)"
        )
        print(
            f"VaR 99%   — 250d rolling mean exceptions: {em.mean_exc_99} (expected: 2.50)"
        )
        print(f"Windows exceeding FRTB limit (97.5% > 30): {em.failed_windows_975}")
        print(f"Windows exceeding FRTB limit (99% > 12):   {em.failed_windows_99}")


if __name__ == "__main__":
    main()
