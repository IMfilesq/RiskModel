import pickle
from logging import getLogger
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from riskmodel.config import Config
from riskmodel.data.load import load_price_data
from riskmodel.data.market_data import MarketData
from riskmodel.data.stooq import write_stooq_data
from riskmodel.data.tiingo import write_tiingo_data
from riskmodel.main_model import main_model

logger = getLogger(__name__)


@hydra.main(
    version_base=None,
    config_name="config",
    config_path=None,
)
def run_main_model(omega_cfg: Config):
    """Runs the main modelon the last window_size days and saves the result as a pickle file in Hydra's output folder."""

    cfg: Config = OmegaConf.to_object(omega_cfg)  # type: ignore[assignment]

    logger.info("Downloading the price data in case the file is missing...")
    if cfg.data.use_stooq:
        write_stooq_data(cfg.data)
    else:
        write_tiingo_data(cfg.data)

    logger.info("Loading price data...")
    data = load_price_data(cfg.data.file_path)

    logger.info(
        f"Running the main model on the {cfg.data.window_size} last days of data"
    )
    model_result = main_model(cfg, MarketData(data[-cfg.data.window_size :]))
    print(model_result)

    logger.info("Saving model result in pkl file")
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = out_dir / "model_result.pkl"
    with pickle_path.open("wb") as f:
        pickle.dump(model_result, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    run_main_model()
