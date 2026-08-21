"""Fixed post-resumption experiment for the revised TEFI model.

The earlier duration analysis ended every scenario in 2022, so longer
interruptions had fewer generations in which to recover and evolve. This
experiment removes that confounding by giving every interruption duration the
same pre-interruption and post-resumption periods. Environments are generated
from a linear trend plus AR(1) residual process estimated from the supplied
temperature series.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tefi_revised import Parameters, Scenario, load_temperature, simulate


def fit_environment_process(temperature: np.ndarray) -> dict[str, float]:
    """Estimate a linear trend and AR(1) residual process."""
    time = np.arange(len(temperature), dtype=float)
    slope, intercept = np.polyfit(time, temperature, 1)
    residuals = temperature - (intercept + slope * time)
    previous, current = residuals[:-1], residuals[1:]
    denominator = float(np.dot(previous, previous))
    phi = float(np.dot(previous, current) / denominator) if denominator > 0 else 0.0
    phi = float(np.clip(phi, -0.95, 0.95))
    innovations = current - phi * previous
    innovation_sd = float(np.std(innovations, ddof=1))
    if not np.isfinite(innovation_sd) or innovation_sd <= 0:
        raise ValueError("Could not estimate a positive environmental innovation SD")
    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "phi": phi,
        "innovation_sd": innovation_sd,
        "residual_sd": float(np.std(residuals, ddof=1)),
    }


def generate_environment(
    length: int,
    fitted: dict[str, float],
    seed: int,
    trend_multiplier: float,
) -> np.ndarray:
    """Generate and standardize a trend + AR(1) environment."""
    rng = np.random.default_rng(seed)
    residual = np.empty(length)
    residual[0] = rng.normal(0.0, fitted["residual_sd"])
    for index in range(1, length):
        residual[index] = (
            fitted["phi"] * residual[index - 1]
            + rng.normal(0.0, fitted["innovation_sd"])
        )
    time = np.arange(length, dtype=float)
    values = fitted["intercept"] + trend_multiplier * fitted["slope"] * time + residual
    sd = float(np.std(values, ddof=1))
    if sd == 0 or not np.isfinite(sd):
        raise ValueError("Generated environment has invalid variance")
    return (values - float(np.mean(values))) / sd


def window_summary(
    frame: pd.DataFrame,
    interruption_start: int,
    interruption_end: int | None,
    post_generations: int,
) -> dict[str, float]:
    if interruption_end is None:
        post_start = len(frame) - post_generations
    else:
        post_start = interruption_end + 1
    post = frame.iloc[post_start : post_start + post_generations]
    immediate = post.iloc[: min(5, len(post))]
    late = post.iloc[-min(20, len(post)) :]
    pre = frame.iloc[:interruption_start]
    final = post.iloc[-1]
    return {
        "pre_fitness": float(pre["mean_fitness"].mean()),
        "pre_plasticity": float(pre["mean_plasticity"].mean()),
        "immediate_post_fitness": float(immediate["mean_fitness"].mean()),
        "immediate_post_plasticity": float(immediate["mean_plasticity"].mean()),
        "post_mean_fitness": float(post["mean_fitness"].mean()),
        "post_mean_plasticity": float(post["mean_plasticity"].mean()),
        "late_post_fitness": float(late["mean_fitness"].mean()),
        "late_post_plasticity": float(late["mean_plasticity"].mean()),
        "final_fitness": float(final["mean_fitness"]),
        "final_plasticity": float(final["mean_plasticity"]),
    }


def run_experiment(
    fitted: dict[str, float],
    params: Parameters,
    durations: list[int],
    trend_multipliers: list[float],
    pre_generations: int,
    post_generations: int,
    replicates: int,
    base_seed: int,
) -> pd.DataFrame:
    rows = []
    for trend_multiplier in trend_multipliers:
        for duration in durations:
            length = pre_generations + duration + post_generations
            years = np.arange(length)
            interruption_end = pre_generations + duration - 1
            interrupted = Scenario(
                "interrupted", ((pre_generations, interruption_end),)
            )
            continuous = Scenario("continuous", ())
            for replicate in range(replicates):
                # Reuse the same AR(1) innovations across trend multipliers so
                # the imposed trend is the only systematic environmental change.
                environment_seed = base_seed + replicate
                environment = generate_environment(
                    length, fitted, environment_seed, trend_multiplier
                )
                # The same environment and evolutionary seed are used for the
                # matched continuous and interrupted populations.
                evolutionary_seed = base_seed + 10_000_000 + replicate
                for scenario in (continuous, interrupted):
                    frame = simulate(
                        environment, years, scenario, params, evolutionary_seed
                    )
                    summary = window_summary(
                        frame,
                        pre_generations,
                        None if scenario.name == "continuous" else interruption_end,
                        post_generations,
                    )
                    rows.append(
                        {
                            "trend_multiplier": trend_multiplier,
                            "interruption_duration": duration,
                            "replicate": replicate,
                            "environment_seed": environment_seed,
                            "evolutionary_seed": evolutionary_seed,
                            "scenario": scenario.name,
                            **summary,
                        }
                    )
    return pd.DataFrame(rows)


def calculate_contrasts(results: pd.DataFrame) -> pd.DataFrame:
    identifiers = ["trend_multiplier", "interruption_duration", "replicate"]
    metrics = [
        column for column in results.columns
        if column.endswith("_fitness") or column.endswith("_plasticity")
    ]
    wide = results.pivot(index=identifiers, columns="scenario", values=metrics)
    rows = []
    for metric in metrics:
        delta = wide[(metric, "interrupted")] - wide[(metric, "continuous")]
        for index, value in delta.items():
            rows.append(
                {
                    "trend_multiplier": index[0],
                    "interruption_duration": index[1],
                    "replicate": index[2],
                    "metric": metric,
                    "delta": float(value),
                }
            )
    return pd.DataFrame(rows)


def summarize_contrasts(contrasts: pd.DataFrame) -> pd.DataFrame:
    return (
        contrasts.groupby(
            ["trend_multiplier", "interruption_duration", "metric"]
        )["delta"]
        .agg(
            median="median",
            lower=lambda x: x.quantile(0.025),
            upper=lambda x: x.quantile(0.975),
            probability_positive=lambda x: np.mean(x > 0),
            n="size",
        )
        .reset_index()
    )


def plot_duration_by_trend(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    output: Path,
) -> None:
    selected = summary[summary["metric"] == metric]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, selected["trend_multiplier"].nunique()))
    for color, (trend, group) in zip(colors, selected.groupby("trend_multiplier")):
        group = group.sort_values("interruption_duration")
        ax.plot(
            group["interruption_duration"], group["median"], marker="o",
            color=color, label=f"{trend:g}× observed trend",
        )
        ax.fill_between(
            group["interruption_duration"], group["lower"], group["upper"],
            color=color, alpha=0.13,
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Interruption duration (generations)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_heatmap(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    output: Path,
) -> None:
    selected = summary[summary["metric"] == metric]
    grid = selected.pivot(
        index="trend_multiplier", columns="interruption_duration", values="median"
    ).sort_index(ascending=False)
    values = grid.to_numpy()
    limit = max(abs(float(np.nanmin(values))), abs(float(np.nanmax(values))), 1e-6)
    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(grid.columns)), [str(x) for x in grid.columns])
    ax.set_yticks(range(len(grid.index)), [f"{x:g}×" for x in grid.index])
    ax.set_xlabel("Interruption duration (generations)")
    ax.set_ylabel("Observed warming-trend multiplier")
    ax.set_title(title)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Interrupted minus continuous")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temperature", type=Path,
        default=Path(__file__).resolve().parents[1] / "Supplementary files" / "Additional Sheets.xlsx",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("fixed_recovery_outputs"))
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--population-size", type=int, default=300)
    parser.add_argument("--pre-generations", type=int, default=30)
    parser.add_argument("--post-generations", type=int, default=60)
    parser.add_argument("--durations", type=int, nargs="+", default=[10, 25, 50, 75, 100, 125])
    parser.add_argument(
        "--trend-multipliers", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5]
    )
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replicates < 5:
        raise ValueError("Use at least five replicates")
    if min(args.durations) < 1:
        raise ValueError("All interruption durations must be positive")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temperature = load_temperature(args.temperature.resolve())
    fitted = fit_environment_process(temperature["Temperature"].to_numpy())
    params = replace(Parameters(), population_size=args.population_size)

    results = run_experiment(
        fitted, params, sorted(set(args.durations)), sorted(set(args.trend_multipliers)),
        args.pre_generations, args.post_generations, args.replicates, args.seed,
    )
    contrasts = calculate_contrasts(results)
    summary = summarize_contrasts(contrasts)
    results.to_csv(output / "fixed_recovery_runs.csv", index=False)
    contrasts.to_csv(output / "fixed_recovery_paired_contrasts.csv", index=False)
    summary.to_csv(output / "fixed_recovery_contrast_summary.csv", index=False)

    plot_duration_by_trend(
        summary, "post_mean_plasticity", "Difference in post-resumption plasticity",
        output / "post_plasticity_by_duration_and_trend.png",
    )
    plot_duration_by_trend(
        summary, "post_mean_fitness", "Difference in post-resumption fitness",
        output / "post_fitness_by_duration_and_trend.png",
    )
    plot_heatmap(
        summary, "post_mean_plasticity",
        "Post-resumption plasticity with equal recovery time",
        output / "post_plasticity_heatmap.png",
    )
    plot_heatmap(
        summary, "post_mean_fitness",
        "Post-resumption fitness with equal recovery time",
        output / "post_fitness_heatmap.png",
    )

    metadata = {
        "parameters": asdict(params),
        "environment_process_fit": fitted,
        "replicates": args.replicates,
        "pre_generations": args.pre_generations,
        "post_generations": args.post_generations,
        "durations": sorted(set(args.durations)),
        "trend_multipliers": sorted(set(args.trend_multipliers)),
        "base_seed": args.seed,
        "contrast_definition": "interrupted minus matched continuous",
    }
    (output / "fixed_recovery_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Fixed-recovery analysis complete: {output}")


if __name__ == "__main__":
    main()
