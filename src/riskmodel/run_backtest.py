import logging
import pickle
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from riskmodel.backtest import backtest
from riskmodel.config import Config
from riskmodel.data.load import load_price_data
from riskmodel.data.market_data import MarketData
from riskmodel.data.stooq import write_stooq_data
from riskmodel.data.tiingo import write_tiingo_data

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_name="config")
def run_backtest(omega_cfg: Config):
    """Runs backtests and saves the result as a pickle file in Hydra's output folder."""

    cfg: Config = OmegaConf.to_object(omega_cfg)  # type: ignore[assignment]
    logger.info("Downloading the price data in case the file is missing...")
    if cfg.data.use_stooq:
        write_stooq_data(cfg.data)
    else:
        write_tiingo_data(cfg.data)

    logger.info("Loading price data...")
    data = load_price_data(cfg.data.file_path)

    logger.info("Running the backtests...")

    backtest_result = backtest(cfg=cfg, data=MarketData(data))
    print(backtest_result)

    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = out_dir / "backtest_result.pkl"
    with pickle_path.open("wb") as f:
        pickle.dump(backtest_result, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    run_backtest()
