"""Robustness and claim-testing analyses for the revised TEFI model.

This script asks when, if ever, cultivation interruption produces greater
plasticity than otherwise identical continuous cultivation.  It reuses the
model in tefi_revised.py and writes analysis-ready CSV files and heatmaps.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tefi_revised import (
    Parameters,
    Scenario,
    default_scenarios,
    load_temperature,
    simulate,
    standardize_environment,
)


def summarize_run(frame: pd.DataFrame) -> dict[str, float]:
    cultivated = frame[frame["active"]]
    final = frame.iloc[-1]
    return {
        "cultivated_mean_fitness": float(cultivated["mean_fitness"].mean()),
        "cultivated_mean_plasticity": float(cultivated["mean_plasticity"].mean()),
        "final_fitness": float(final["mean_fitness"]),
        "final_plasticity": float(final["mean_plasticity"]),
        "minimum_fitness": float(frame["mean_fitness"].min()),
        "maximum_damage": float(frame["damage"].max()),
    }


def paired_runs(
    environment: np.ndarray,
    years: np.ndarray,
    scenarios: list[Scenario],
    params: Parameters,
    replicates: int,
    base_seed: int,
    extra: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Use the same replicate seed for every scenario to create paired contrasts."""
    rows = []
    extra = extra or {}
    for replicate in range(replicates):
        seed = base_seed + replicate
        for scenario in scenarios:
            summary = summarize_run(simulate(environment, years, scenario, params, seed))
            rows.append(
                {"replicate": replicate, "seed": seed, "scenario": scenario.name,
                 **extra, **summary}
            )
    return pd.DataFrame(rows)


def paired_contrasts(results: pd.DataFrame) -> pd.DataFrame:
    """Subtract the matched continuous outcome from every interrupted outcome."""
    metrics = [
        "cultivated_mean_fitness", "cultivated_mean_plasticity",
        "final_fitness", "final_plasticity", "minimum_fitness",
    ]
    index_columns = [
        c for c in results.columns
        if c not in {"scenario", "seed", *metrics, "maximum_damage"}
    ]
    wide = results.pivot(index=index_columns, columns="scenario", values=metrics)
    rows = []
    scenarios = [x for x in results["scenario"].unique() if x != "continuous"]
    for metric in metrics:
        for scenario in scenarios:
            delta = wide[(metric, scenario)] - wide[(metric, "continuous")]
            rows.extend(
                {**dict(zip(index_columns, idx if isinstance(idx, tuple) else (idx,))),
                 "scenario": scenario, "metric": metric, "delta": float(value)}
                for idx, value in delta.items()
            )
    return pd.DataFrame(rows)


def contrast_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    grouping = [
        c for c in contrasts.columns
        if c not in {"replicate", "delta", "seed"}
    ]
    return (
        contrasts.groupby(grouping, dropna=False)["delta"]
        .agg(
            median="median",
            lower=lambda x: x.quantile(0.025),
            upper=lambda x: x.quantile(0.975),
            probability_positive=lambda x: np.mean(x > 0),
            n="size",
        )
        .reset_index()
    )


def duration_response(
    environment: np.ndarray,
    years: np.ndarray,
    params: Parameters,
    replicates: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    durations = np.round(np.arange(0.0, 0.81, 0.10), 2)
    frames = []
    for fraction in durations:
        if fraction == 0:
            scenario = Scenario("continuous", ())
        else:
            start = int(round(0.15 * (len(years) - 1)))
            length = max(1, int(round(fraction * len(years))))
            scenario = Scenario("interrupted", ((start, min(len(years) - 1, start + length - 1)),))
        continuous = Scenario("continuous", ())
        scenarios = [continuous] if fraction == 0 else [continuous, scenario]
        frames.append(
            paired_runs(
                environment, years, scenarios, params, replicates, base_seed,
                {"duration_fraction": fraction},
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    contrasts = paired_contrasts(raw[raw["duration_fraction"] > 0])
    return raw, contrast_summary(contrasts)


def phase_diagram(
    environment: np.ndarray,
    years: np.ndarray,
    base: Parameters,
    scenario: Scenario,
    replicates: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reliabilities = np.round(np.linspace(0.4, 1.0, 7), 2)
    costs = np.round(np.linspace(0.0, 0.24, 7), 3)
    frames = []
    for reliability in reliabilities:
        for cost in costs:
            params = replace(base, cue_reliability=float(reliability), plasticity_cost=float(cost))
            frames.append(
                paired_runs(
                    environment, years, [Scenario("continuous", ()), scenario],
                    params, replicates, base_seed,
                    {"cue_reliability": reliability, "plasticity_cost": cost},
                )
            )
    raw = pd.concat(frames, ignore_index=True)
    contrasts = paired_contrasts(raw)
    return raw, contrast_summary(contrasts)


def correlation_sensitivity(
    environment: np.ndarray,
    years: np.ndarray,
    base: Parameters,
    scenarios: list[Scenario],
    replicates: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for rho in (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75):
        params = replace(base, mutation_correlation=rho)
        frames.append(
            paired_runs(
                environment, years, scenarios, params, replicates, base_seed,
                {"mutation_correlation": rho},
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    return raw, contrast_summary(paired_contrasts(raw))


def environmental_controls(
    observed: np.ndarray,
    years: np.ndarray,
    params: Parameters,
    scenarios: list[Scenario],
    replicates: int,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    time = np.arange(len(observed))
    trend = np.polyval(np.polyfit(time, observed, 1), time)
    detrended = observed - trend
    rng = np.random.default_rng(base_seed + 50_000_000)
    shuffled = rng.permutation(observed)
    controls = {
        "observed": observed,
        "detrended": standardize_environment(detrended),
        "shuffled": shuffled,
    }
    frames = []
    for name, environment in controls.items():
        frames.append(
            paired_runs(
                environment, years, scenarios, params, replicates, base_seed,
                {"environment_control": name},
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    return raw, contrast_summary(paired_contrasts(raw))


def heatmap(
    summary: pd.DataFrame,
    metric: str,
    output: Path,
    title: str,
) -> None:
    selected = summary[summary["metric"] == metric]
    grid = selected.pivot(
        index="plasticity_cost", columns="cue_reliability", values="median"
    ).sort_index(ascending=False)
    values = grid.to_numpy()
    limit = max(abs(np.nanmin(values)), abs(np.nanmax(values)), 1e-6)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(grid.columns)), [f"{x:.2f}" for x in grid.columns])
    ax.set_yticks(range(len(grid.index)), [f"{x:.2f}" for x in grid.index])
    ax.set_xlabel("Environmental cue reliability")
    ax.set_ylabel("Cost of plasticity")
    ax.set_title(title)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Interrupted minus continuous")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_duration(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for ax, metric, ylabel in (
        (axes[0], "cultivated_mean_plasticity", "Difference in mean plasticity"),
        (axes[1], "cultivated_mean_fitness", "Difference in mean fitness"),
    ):
        selected = summary[summary["metric"] == metric].sort_values("duration_fraction")
        ax.axhline(0, color="black", linewidth=1)
        ax.plot(selected["duration_fraction"], selected["median"], marker="o")
        ax.fill_between(
            selected["duration_fraction"], selected["lower"], selected["upper"], alpha=0.2
        )
        ax.set_xlabel("Interruption duration / series length")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temperature", type=Path,
        default=Path(__file__).resolve().parents[1] / "Supplementary files" / "Additional Sheets.xlsx",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("robustness_outputs"))
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--population-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replicates < 5:
        raise ValueError("Use at least five replicates; 20 or more is recommended")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temperature = load_temperature(args.temperature.resolve())
    environment = standardize_environment(temperature["Temperature"].to_numpy())
    years = temperature["Year"].to_numpy()
    params = replace(Parameters(), population_size=args.population_size)
    scenarios = default_scenarios(len(years))
    interrupted = [s for s in scenarios if s.name != "continuous"]

    baseline = paired_runs(environment, years, scenarios, params, args.replicates, args.seed)
    baseline_contrasts = paired_contrasts(baseline)
    baseline.to_csv(output / "baseline_paired_runs.csv", index=False)
    contrast_summary(baseline_contrasts).to_csv(
        output / "baseline_paired_contrasts.csv", index=False
    )

    duration_raw, duration_summary = duration_response(
        environment, years, params, args.replicates, args.seed
    )
    duration_raw.to_csv(output / "duration_response_runs.csv", index=False)
    duration_summary.to_csv(output / "duration_response_contrasts.csv", index=False)
    plot_duration(duration_summary, output / "duration_response.png")

    # The long interruption is the strongest stress test and the main collapse case.
    long_scenario = next(s for s in scenarios if s.name == "long")
    phase_raw, phase_summary = phase_diagram(
        environment, years, params, long_scenario, args.replicates, args.seed
    )
    phase_raw.to_csv(output / "cue_cost_phase_runs.csv", index=False)
    phase_summary.to_csv(output / "cue_cost_phase_contrasts.csv", index=False)
    heatmap(
        phase_summary, "cultivated_mean_plasticity",
        output / "phase_diagram_plasticity.png",
        "Long interruption effect on evolved plasticity",
    )
    heatmap(
        phase_summary, "cultivated_mean_fitness",
        output / "phase_diagram_fitness.png",
        "Long interruption effect on fitness",
    )

    correlation_raw, correlation_summary = correlation_sensitivity(
        environment, years, params, scenarios, args.replicates, args.seed
    )
    correlation_raw.to_csv(output / "genetic_correlation_runs.csv", index=False)
    correlation_summary.to_csv(output / "genetic_correlation_contrasts.csv", index=False)

    control_raw, control_summary = environmental_controls(
        environment, years, params, scenarios, args.replicates, args.seed
    )
    control_raw.to_csv(output / "environment_control_runs.csv", index=False)
    control_summary.to_csv(output / "environment_control_contrasts.csv", index=False)

    metadata = {
        "parameters": asdict(params), "replicates": args.replicates,
        "base_seed": args.seed, "temperature_source": str(args.temperature.resolve()),
        "contrast_definition": "interrupted minus seed-matched continuous",
        "interval_definition": "2.5th and 97.5th percentiles across paired replicates",
    }
    (output / "robustness_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"TEFI robustness analyses complete: {output}")


if __name__ == "__main__":
    main()
