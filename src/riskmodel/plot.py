from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from matplotlib.figure import Figure

from riskmodel.data.market_data import MarketData
from riskmodel.models.returns import MixedPareto
from riskmodel.schemas import FrtbPlots, SingleFigResult


class NonFRTBvarException(Exception):
    "Use 0.99 and 0.975 VaR levels for FRTB plot (set in config)"


def _get_plot_path(subdir: str, ticker: str) -> Path:
    """Creates the target subdirectory in Hydra's output folder and returns the PNG file path."""

    base_path = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = base_path / "plots" / subdir
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir / f"{ticker}.png"


def hist(data: np.ndarray, ticker: str) -> Figure:
    """Creates, saves, and returns a histogram in Hydra's output folder."""

    fig, ax = plt.subplots()
    file_path = _get_plot_path("resid_hist", ticker)

    ax.hist(data, bins="fd")
    ax.set_title(f"{ticker} garch standardized residuals")
    ax.grid(True, alpha=0.3)

    fig.savefig(file_path)
    plt.close(fig)
    return fig


def density(dist: MixedPareto, ticker: str, _min: float, _max: float) -> Figure:
    """Creates, saves, and returns a PDF plot in Hydra's output folder."""

    fig, ax = plt.subplots()
    file_path = _get_plot_path("resid_pdf", ticker)

    v_l = dist.v_l
    v_u = dist.v_u

    x = np.linspace(_min, _max, min(1000, int(np.ceil((_max - _min) * 1000))))
    mask_l = x < v_l
    mask_c = (v_l <= x) & (x <= v_u)
    mask_u = x > v_u

    p = dist._pdf(x)

    ax.plot(x[mask_l], p[mask_l], color="red", label="GPD tails")
    ax.axvline(v_l, color="dimgray", linestyle="--", alpha=0.75, label="Thresholds")
    ax.plot(x[mask_c], p[mask_c], color="blue", label="Empirical center")
    ax.axvline(v_u, color="dimgray", linestyle="--", alpha=0.75)
    ax.plot(x[mask_u], p[mask_u], color="red")

    y_pos = max(p) * 0.75
    ax.text(
        v_l - 0.2,
        y_pos,
        f"{dist.q_l * 100:.2g}%",
        ha="right",
        color="dimgray",
        fontsize=9,
    )
    ax.text(
        v_u + 0.2,
        y_pos,
        f"{dist.q_u * 100:.2g}%",
        ha="left",
        color="dimgray",
        fontsize=9,
    )

    ax.set_title(f"{ticker} probability density function (PDF)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(_min - 0.05, _max + 0.05)
    ax.set_ylim(min(p) - 0.01, max(p) + 0.01)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.3)

    fig.savefig(file_path)
    plt.close(fig)
    return fig


def distribution(dist: MixedPareto, ticker: str, _min: float, _max: float) -> Figure:
    """Creates, saves, and returns a CDF plot in Hydra's output folder."""

    fig, ax = plt.subplots()
    file_path = _get_plot_path("resid_cdf", ticker)

    v_l = dist.v_l
    v_u = dist.v_u

    t = np.linspace(_min, _max, int(np.ceil((_max - _min) * 1000)))
    mask_l = t < v_l
    mask_c = (v_l <= t) & (t <= v_u)
    mask_u = t > v_u

    p = dist._cdf(t)

    ax.plot(t[mask_l], p[mask_l], color="red")
    ax.plot(t[mask_c], p[mask_c], color="blue")
    ax.plot(t[mask_u], p[mask_u], color="red")

    ax.set_title(f"{ticker} cumulative distribution function (CDF)")
    ax.set_xlabel("t")
    ax.set_ylabel("p")
    ax.set_xlim(_min - 0.1, _max + 0.1)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    fig.savefig(file_path)
    plt.close(fig)
    return fig


def quantile(dist: MixedPareto, ticker: str) -> Figure:
    """Creates, saves, and returns a PPF plot in Hydra's output folder."""

    fig, ax = plt.subplots()
    file_path = _get_plot_path("resid_ppf", ticker)

    _min_p = 0.001
    _max_p = 0.999

    q_l = dist.q_l
    q_u = dist.q_u

    p = np.linspace(_min_p, _max_p, int(np.ceil((_max_p - _min_p) * 1000)))
    mask_l = p < q_l
    mask_c = (q_l <= p) & (p <= q_u)
    mask_u = p > q_u

    t = dist._ppf(p)

    ax.plot(p[mask_l], t[mask_l], color="red")
    ax.plot(p[mask_c], t[mask_c], color="blue")
    ax.plot(p[mask_u], t[mask_u], color="red")

    ax.set_title(f"{ticker} quantile function (PPF)")
    ax.set_xlabel("p")
    ax.set_ylabel("t")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(min(t) - 0.1, max(t) + 0.1)
    ax.grid(True, alpha=0.3)

    fig.savefig(file_path)
    plt.close(fig)
    return fig


def graphs_single(data: MarketData, dist: dict[str, MixedPareto]) -> SingleFigResult:
    """Creates, saves, and returns individual histogram, PDF, CDF, and PPF plots for all tickers in Hydra's output folder."""

    hists = {}
    dens = {}
    dists = {}
    quantiles = {}

    for ticker in data.df.columns:
        data_single = data.df[ticker].to_numpy()
        dist_single = dist[ticker]
        _min = min(data_single)
        _max = max(data_single)

        hists[ticker] = hist(data_single, ticker)
        dens[ticker] = density(dist_single, ticker, _min, _max)
        dists[ticker] = distribution(dist_single, ticker, _min, _max)
        quantiles[ticker] = quantile(dist_single, ticker)

    return SingleFigResult(hist=hists, quantile=quantiles, dist=dists, density=dens)


def _plot(ticker: str, data: np.ndarray, dist: MixedPareto, plots_dir: Path) -> Figure:
    """Creates, saves, and returns a stacked 2x2 diagnostic plot (histogram, PDF, CDF, and PPF) in the given directory."""

    _min = min(data)
    _max = max(data)
    v_l = dist.v_l
    v_u = dist.v_u
    q_l = dist.q_l
    q_u = dist.q_u

    # PDF and CDF arguments
    x = np.linspace(_min, _max, min(1000, int(np.ceil((_max - _min) * 1000))))
    mask_l = x < v_l
    mask_c = (v_l <= x) & (x <= v_u)
    mask_u = x > v_u

    pdf_values = dist._pdf(x)
    cdf_values = dist._cdf(x)

    # PPF arguments
    p = np.linspace(0.001, 0.999, 1000)
    p_l = p < q_l
    p_c = (q_l < p) & (p <= q_u)
    p_u = p >= q_u

    ppf_values = dist._ppf(p)

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle(
        f"{ticker} GARCH standardized residuals", fontsize=14, fontweight="bold"
    )

    # Histogram
    ax = axes[0, 0]
    ax.hist(data, bins="fd")
    ax.set_title("Histogram")
    ax.grid(True, alpha=0.3)

    # Density
    ax = axes[0, 1]
    ax.plot(x[mask_l], pdf_values[mask_l], color="red", label="GPD tails")
    ax.axvline(v_l, color="dimgray", linestyle="--", alpha=0.75, label="Thresholds")
    ax.plot(x[mask_c], pdf_values[mask_c], color="blue", label="Empirical center")
    ax.axvline(v_u, color="dimgray", linestyle="--", alpha=0.75)
    ax.plot(x[mask_u], pdf_values[mask_u], color="red")
    y_pos = max(pdf_values) * 0.75
    ax.text(
        v_l - 0.2, y_pos, f"{q_l * 100:.2g}%", ha="right", color="dimgray", fontsize=9
    )
    ax.text(
        v_u + 0.2, y_pos, f"{q_u * 100:.2g}%", ha="left", color="dimgray", fontsize=9
    )
    ax.set_title("Probability density function (PDF)")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_xlim(_min - 0.05, _max + 0.05)
    ax.set_ylim(min(pdf_values) - 0.01, max(pdf_values) + 0.01)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.3)

    # Distribution
    ax = axes[1, 0]
    ax.plot(x[mask_l], cdf_values[mask_l], color="red")
    ax.plot(x[mask_c], cdf_values[mask_c], color="blue")
    ax.plot(x[mask_u], cdf_values[mask_u], color="red")
    ax.set_title("Cumulative distribution function (CDF)")
    ax.set_xlabel("t")
    ax.set_ylabel("p")
    ax.set_xlim(_min - 0.1, _max + 0.1)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Quantile function
    ax = axes[1, 1]
    ax.plot(p[p_l], ppf_values[p_l], color="red")
    ax.plot(p[p_c], ppf_values[p_c], color="blue")
    ax.plot(p[p_u], ppf_values[p_u], color="red")
    ax.set_title("Percent point function (PPF)")
    ax.set_xlabel("p")
    ax.set_ylabel("t")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(min(ppf_values) - 0.1, max(ppf_values) + 0.1)
    ax.grid(True, alpha=0.3)

    plots_dir.mkdir(parents=True, exist_ok=True)
    file_path = plots_dir / f"{ticker}.png"
    fig.savefig(file_path, bbox_inches="tight")
    plt.close(fig)
    return fig


def graphs(data: MarketData, dist: dict[str, MixedPareto]) -> dict[str, Figure]:
    """Creates, saves, and returns stacked 2x2 diagnostic plots for all tickers in Hydra's output folder."""

    base_path = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = base_path / "plots" / "stacked_plots"

    plots_dir.mkdir(parents=True, exist_ok=True)

    result = {}
    for ticker in data.df.columns:
        result[ticker] = _plot(
            ticker, data.df[ticker].to_numpy(), dist[ticker], plots_dir
        )
    return result


def _build_single_frtb_plot(
    x: range,
    series: pd.Series,
    title: str,
    expected: float,
    limit: float,
    x_label: str | None = None,
) -> Figure:
    """Creates and returns a single FRTB rolling exceptions plot with expected and limit lines."""

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(x, series, color="blue", label="250d rolling exceptions")
    ax.axhline(expected, color="green", linestyle="--", label=f"Expected ({expected})")
    ax.axhline(limit, color="red", linestyle="--", label=f"FRTB limit ({limit})")
    ax.set_title(title)
    ax.set_ylabel("Exceptions")
    if x_label:
        ax.set_xlabel(x_label)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    return fig


def frtb_violations_plot(
    rolling_violation: pd.DataFrame, window_size: int
) -> FrtbPlots:
    """Creates, saves, and returns FRTB rolling exceptions plots for 97.5% and 99% VaR levels in Hydra's output folder."""

    var_cols = rolling_violation.columns
    if 0.99 not in var_cols or 0.975 not in var_cols:
        raise NonFRTBvarException()

    base_path = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = base_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    x = range(window_size + 1, window_size + 1 + len(rolling_violation))

    fig_0975 = _build_single_frtb_plot(
        x=x,
        series=rolling_violation[0.975],
        title="VaR 97.5%",
        expected=6.25,
        limit=30,
    )
    fig_099 = _build_single_frtb_plot(
        x=x,
        series=rolling_violation[0.99],
        title="VaR 99%",
        expected=2.5,
        limit=12,
        x_label="Day",
    )

    fig_0975.savefig(plots_dir / "FRTB_results_0975.png")
    fig_099.savefig(plots_dir / "FRTB_results_099.png")

    plt.close(fig_0975)
    plt.close(fig_099)

    return FrtbPlots(plt099=fig_099, plt0975=fig_0975)
