"""Revised Trait-Environment Fitness Interaction (TEFI) simulation.

The model represents each individual by a heritable reaction norm

    phenotype = intercept + plasticity * environmental_cue

and assigns bounded absolute viability from phenotype-optimum mismatch and a
cost of plasticity.  Active populations undergo viability selection and
reproduction.  During cultivation interruptions the population is stored
without selection or reproduction; interruption damage accumulates linearly
and recovers exponentially after cultivation resumes.

This script is intentionally self-contained and portable.  It reads the NOAA
temperature series from the workbook already supplied with the manuscript and
writes all outputs beneath --output-dir.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Parameters:
    population_size: int = 300
    mismatch_width: float = 0.65
    plasticity_cost: float = 0.08
    intercept_mutation_sd: float = 0.035
    plasticity_mutation_sd: float = 0.025
    mutation_correlation: float = 0.0
    cue_reliability: float = 0.90
    interruption_damage_rate: float = 0.004
    recovery_rate: float = 0.08
    max_damage: float = 0.80
    initial_intercept_sd: float = 0.18
    initial_plasticity_mean: float = 0.10
    initial_plasticity_sd: float = 0.06
    plasticity_min: float = -0.5
    plasticity_max: float = 1.5


@dataclass(frozen=True)
class Scenario:
    name: str
    interruptions: tuple[tuple[int, int], ...]


def load_temperature(path: Path) -> pd.DataFrame:
    """Load Year and Temperature from CSV or the manuscript XLSX workbook."""
    if not path.exists():
        raise FileNotFoundError(f"Temperature input not found: {path}")
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    else:
        raw = pd.read_excel(path, sheet_name=0, header=None)
        header_rows = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Year")]
        if len(header_rows) != 1:
            raise ValueError("Could not uniquely locate the Year header in the workbook")
        row = int(header_rows[0])
        data = pd.read_excel(path, sheet_name=0, header=row)
    required = {"Year", "Temperature"}
    if not required.issubset(data.columns):
        raise ValueError(f"Input must contain columns {sorted(required)}")
    data = data.loc[:, ["Year", "Temperature"]].dropna().copy()
    data["Year"] = data["Year"].astype(int)
    data["Temperature"] = data["Temperature"].astype(float)
    if len(data) < 20:
        raise ValueError("Temperature series is unexpectedly short")
    return data.reset_index(drop=True)


def default_scenarios(n_years: int) -> list[Scenario]:
    """Return standardized stress-test scenarios (not historical categories)."""
    def interval(start_fraction: float, duration_fraction: float) -> tuple[int, int]:
        start = int(round(start_fraction * (n_years - 1)))
        duration = max(1, int(round(duration_fraction * n_years)))
        return start, min(n_years - 1, start + duration - 1)

    recurrent = tuple(
        (start, min(n_years - 1, start + max(2, n_years // 20) - 1))
        for start in (n_years // 5, 2 * n_years // 5, 3 * n_years // 5)
    )
    return [
        Scenario("continuous", ()),
        Scenario("short", (interval(0.15, 0.25),)),
        Scenario("mid", (interval(0.15, 0.50),)),
        Scenario("long", (interval(0.15, 0.75),)),
        Scenario("recurrent", recurrent),
    ]


def active_mask(n_years: int, scenario: Scenario) -> np.ndarray:
    active = np.ones(n_years, dtype=bool)
    for start, end in scenario.interruptions:
        if not (0 <= start <= end < n_years):
            raise ValueError(f"Invalid interruption ({start}, {end}) in {scenario.name}")
        active[start : end + 1] = False
    return active


def standardize_environment(temperature: np.ndarray) -> np.ndarray:
    sd = float(np.std(temperature, ddof=1))
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("Temperature must have non-zero finite variance")
    return (temperature - float(np.mean(temperature))) / sd


def absolute_fitness(
    intercept: np.ndarray,
    plasticity: np.ndarray,
    cue: float,
    optimum: float,
    damage: float,
    params: Parameters,
) -> np.ndarray:
    phenotype = intercept + plasticity * cue
    mismatch = phenotype - optimum
    stabilizing = np.exp(-0.5 * (mismatch / params.mismatch_width) ** 2)
    cost = np.exp(-params.plasticity_cost * plasticity**2)
    viability = stabilizing * cost * (1.0 - damage)
    return np.clip(viability, 0.0, 1.0)


def mutation_covariance(params: Parameters) -> np.ndarray:
    rho = params.mutation_correlation
    if not -0.99 <= rho <= 0.99:
        raise ValueError("mutation_correlation must lie in [-0.99, 0.99]")
    a = params.intercept_mutation_sd
    b = params.plasticity_mutation_sd
    return np.array([[a * a, rho * a * b], [rho * a * b, b * b]])


def simulate(
    environment: np.ndarray,
    years: np.ndarray,
    scenario: Scenario,
    params: Parameters,
    seed: int,
    *,
    no_damage: bool = False,
    no_recovery: bool = False,
    no_plasticity_cost: bool = False,
) -> pd.DataFrame:
    """Simulate one replicate and return annual population summaries."""
    rng = np.random.default_rng(seed)
    n = params.population_size
    p = replace(params, plasticity_cost=0.0) if no_plasticity_cost else params
    intercept = rng.normal(environment[0], p.initial_intercept_sd, n)
    plasticity = np.clip(
        rng.normal(p.initial_plasticity_mean, p.initial_plasticity_sd, n),
        p.plasticity_min,
        p.plasticity_max,
    )
    active = active_mask(len(years), scenario)
    cov = mutation_covariance(p)
    damage = 0.0
    records: list[dict[str, float | int | str | bool]] = []

    for t, (year, optimum) in enumerate(zip(years, environment)):
        cue_noise_sd = np.sqrt(max(0.0, 1.0 - p.cue_reliability**2))
        cue = p.cue_reliability * optimum + cue_noise_sd * rng.normal()

        if active[t]:
            if not no_recovery:
                damage *= np.exp(-p.recovery_rate)
            fitness = absolute_fitness(intercept, plasticity, cue, optimum, damage, p)
            total = float(fitness.sum())
            probabilities = fitness / total if total > 0 else np.full(n, 1.0 / n)
            parents = rng.choice(n, size=n, replace=True, p=probabilities)
            offspring = np.column_stack((intercept[parents], plasticity[parents]))
            offspring += rng.multivariate_normal([0.0, 0.0], cov, size=n)
            intercept = offspring[:, 0]
            plasticity = np.clip(offspring[:, 1], p.plasticity_min, p.plasticity_max)
        else:
            if not no_damage:
                damage = min(p.max_damage, damage + p.interruption_damage_rate)
            # Stored population: no cultivation, selection, reproduction, or mutation.
            fitness = absolute_fitness(intercept, plasticity, cue, optimum, damage, p)

        records.append(
            {
                "scenario": scenario.name,
                "seed": seed,
                "year": int(year),
                "time_index": t,
                "active": bool(active[t]),
                "environment": float(optimum),
                "cue": float(cue),
                "damage": float(damage),
                "mean_fitness": float(np.mean(fitness)),
                "mean_intercept": float(np.mean(intercept)),
                "mean_plasticity": float(np.mean(plasticity)),
                "sd_plasticity": float(np.std(plasticity, ddof=1)),
            }
        )
    return pd.DataFrame.from_records(records)


def run_replicates(
    temperature: pd.DataFrame,
    params: Parameters,
    scenarios: Iterable[Scenario],
    replicates: int,
    base_seed: int,
    **simulation_options: bool,
) -> pd.DataFrame:
    environment = standardize_environment(temperature["Temperature"].to_numpy())
    years = temperature["Year"].to_numpy()
    frames = []
    for scenario_index, scenario in enumerate(scenarios):
        for replicate in range(replicates):
            seed = base_seed + scenario_index * 100_000 + replicate
            frame = simulate(
                environment, years, scenario, params, seed, **simulation_options
            )
            frame["replicate"] = replicate
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def interval_summary(results: pd.DataFrame) -> pd.DataFrame:
    variables = ["mean_fitness", "mean_intercept", "mean_plasticity", "damage"]
    long = results.melt(
        id_vars=["scenario", "year", "time_index", "active"],
        value_vars=variables,
        var_name="metric",
        value_name="value",
    )
    return (
        long.groupby(["scenario", "year", "time_index", "active", "metric"])["value"]
        .agg(
            median="median",
            lower=lambda x: x.quantile(0.025),
            upper=lambda x: x.quantile(0.975),
        )
        .reset_index()
    )


def endpoint_summary(results: pd.DataFrame) -> pd.DataFrame:
    last = results.loc[results.groupby(["scenario", "replicate"])["time_index"].idxmax()]
    return (
        last.groupby("scenario")
        .agg(
            fitness_median=("mean_fitness", "median"),
            fitness_lower=("mean_fitness", lambda x: x.quantile(0.025)),
            fitness_upper=("mean_fitness", lambda x: x.quantile(0.975)),
            plasticity_median=("mean_plasticity", "median"),
            plasticity_lower=("mean_plasticity", lambda x: x.quantile(0.025)),
            plasticity_upper=("mean_plasticity", lambda x: x.quantile(0.975)),
        )
        .reset_index()
    )


def plot_trajectories(summary: pd.DataFrame, output: Path) -> None:
    colors = {
        "continuous": "#276FBF",
        "short": "#3AA76D",
        "mid": "#E0A21A",
        "long": "#C94C4C",
        "recurrent": "#7656A5",
    }
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for axis, metric, ylabel in (
        (axes[0], "mean_fitness", "Mean absolute fitness"),
        (axes[1], "mean_plasticity", "Mean reaction-norm slope"),
    ):
        selected = summary[summary["metric"] == metric]
        for scenario, group in selected.groupby("scenario", sort=False):
            axis.plot(group["year"], group["median"], label=scenario, color=colors[scenario])
            axis.fill_between(
                group["year"], group["lower"], group["upper"],
                color=colors[scenario], alpha=0.16, linewidth=0,
            )
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=3, frameon=False)
    axes[1].set_xlabel("Year")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_tradeoff(results: pd.DataFrame, output: Path) -> pd.DataFrame:
    active = results[results["active"]].copy()
    points = (
        active.groupby(["scenario", "replicate"])
        .agg(fitness=("mean_fitness", "mean"), plasticity=("mean_plasticity", "mean"))
        .reset_index()
    )
    rows = []
    fig, ax = plt.subplots(figsize=(8, 6))
    for scenario, group in points.groupby("scenario", sort=False):
        ax.scatter(group["plasticity"], group["fitness"], s=18, alpha=0.5, label=scenario)
        if len(group) >= 3 and group["plasticity"].nunique() >= 3:
            coefficients = np.polyfit(group["plasticity"], group["fitness"], 2)
            grid = np.linspace(group["plasticity"].min(), group["plasticity"].max(), 100)
            fitted = np.polyval(coefficients, grid)
            ax.plot(grid, fitted, linewidth=2)
            a, b, _ = coefficients
            optimum = -b / (2 * a) if a < 0 else np.nan
            if np.isfinite(optimum) and grid.min() <= optimum <= grid.max():
                optimum_fitness = float(np.polyval(coefficients, optimum))
            else:
                optimum = np.nan
                optimum_fitness = np.nan
            rows.append(
                {"scenario": scenario, "quadratic": a, "linear": b,
                 "estimated_optimal_plasticity": optimum,
                 "estimated_fitness_at_optimum": optimum_fitness}
            )
    ax.set_xlabel("Mean reaction-norm slope")
    ax.set_ylabel("Mean absolute fitness during cultivated years")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return pd.DataFrame(rows)


def run_ablation(
    temperature: pd.DataFrame,
    params: Parameters,
    scenario: Scenario,
    replicates: int,
    base_seed: int,
) -> pd.DataFrame:
    variants = {
        "full": {},
        "no_interruption_damage": {"no_damage": True},
        "no_recovery": {"no_recovery": True},
        "no_plasticity_cost": {"no_plasticity_cost": True},
    }
    frames = []
    for name, options in variants.items():
        result = run_replicates(
            # Identical seeds make ablation contrasts paired: the variant is the
            # only systematic difference between corresponding replicates.
            temperature, params, [scenario], replicates, base_seed,
            **options,
        )
        result["variant"] = name
        frames.append(result)
    combined = pd.concat(frames, ignore_index=True)
    last = combined.loc[
        combined.groupby(["variant", "replicate"])["time_index"].idxmax()
    ]
    return (
        last.groupby("variant")
        .agg(
            final_fitness_median=("mean_fitness", "median"),
            final_fitness_lower=("mean_fitness", lambda x: x.quantile(0.025)),
            final_fitness_upper=("mean_fitness", lambda x: x.quantile(0.975)),
            final_plasticity_median=("mean_plasticity", "median"),
        )
        .reset_index()
    )


def run_sobol(
    temperature: pd.DataFrame,
    base: Parameters,
    scenario: Scenario,
    sample_size: int,
    stochastic_replicates: int,
    base_seed: int,
) -> pd.DataFrame:
    """Run Saltelli/Sobol analysis using replicate-averaged model responses."""
    try:
        from SALib.analyze import sobol
        from SALib.sample import saltelli
    except ImportError as exc:
        raise RuntimeError("Install SALib to run --sobol") from exc

    if sample_size < 64 or sample_size & (sample_size - 1):
        raise ValueError("Sobol sample size must be a power of two and at least 64")
    problem = {
        "num_vars": 7,
        "names": [
            "mismatch_width", "plasticity_cost", "intercept_mutation_sd",
            "plasticity_mutation_sd", "cue_reliability",
            "interruption_damage_rate", "recovery_rate",
        ],
        "bounds": [
            [0.35, 1.00], [0.0, 0.25], [0.01, 0.08], [0.005, 0.06],
            [0.40, 1.00], [0.0, 0.012], [0.01, 0.25],
        ],
    }
    samples = saltelli.sample(problem, sample_size, calc_second_order=False)
    environment = standardize_environment(temperature["Temperature"].to_numpy())
    years = temperature["Year"].to_numpy()
    fitness_output = np.empty(len(samples))
    plasticity_output = np.empty(len(samples))
    for i, values in enumerate(samples):
        params = replace(base, **dict(zip(problem["names"], values)))
        outcomes = []
        for replicate in range(stochastic_replicates):
            # Common random-number seeds reduce Monte Carlo noise between samples.
            result = simulate(environment, years, scenario, params, base_seed + replicate)
            cultivated = result[result["active"]]
            outcomes.append(
                (cultivated["mean_fitness"].mean(), cultivated["mean_plasticity"].mean())
            )
        fitness_output[i], plasticity_output[i] = np.mean(outcomes, axis=0)

    rows = []
    for response, values in (
        ("fitness", fitness_output), ("plasticity", plasticity_output)
    ):
        indices = sobol.analyze(
            problem, values, calc_second_order=False, conf_level=0.95,
            print_to_console=False, seed=base_seed,
        )
        for j, name in enumerate(problem["names"]):
            rows.append(
                {"scenario": scenario.name, "response": response, "parameter": name,
                 "S1": indices["S1"][j], "S1_conf": indices["S1_conf"][j],
                 "ST": indices["ST"][j], "ST_conf": indices["ST_conf"][j],
                 "base_sample_size": sample_size,
                 "stochastic_replicates": stochastic_replicates}
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temperature",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Supplementary files" / "Additional Sheets.xlsx",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("tefi_outputs"))
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--sobol", action="store_true")
    parser.add_argument("--sobol-sample-size", type=int, default=256)
    parser.add_argument("--sobol-replicates", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replicates < 2:
        raise ValueError("Use at least two replicates to estimate uncertainty")
    if args.population_size < 20:
        raise ValueError("Population size must be at least 20")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    temperature = load_temperature(args.temperature.resolve())
    params = replace(Parameters(), population_size=args.population_size)
    scenarios = default_scenarios(len(temperature))

    results = run_replicates(temperature, params, scenarios, args.replicates, args.seed)
    summary = interval_summary(results)
    endpoints = endpoint_summary(results)
    ablation = run_ablation(
        temperature, params, next(x for x in scenarios if x.name == "long"),
        args.replicates, args.seed + 9_000_000,
    )
    tradeoff = plot_tradeoff(results, output / "fitness_plasticity_tradeoff.png")
    plot_trajectories(summary, output / "trajectories_with_95pct_intervals.png")

    results.to_csv(output / "annual_replicate_results.csv", index=False)
    summary.to_csv(output / "annual_interval_summary.csv", index=False)
    endpoints.to_csv(output / "endpoint_summary.csv", index=False)
    ablation.to_csv(output / "long_interruption_ablation.csv", index=False)
    tradeoff.to_csv(output / "quadratic_tradeoff_models.csv", index=False)
    temperature.to_csv(output / "temperature_input_used.csv", index=False)
    metadata = {
        "parameters": asdict(params),
        "scenarios": [asdict(s) for s in scenarios],
        "replicates": args.replicates,
        "base_seed": args.seed,
        "temperature_source": str(args.temperature.resolve()),
        "fitness_definition": "bounded absolute viability in [0,1]",
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if args.sobol:
        sobol_frames = []
        for scenario in scenarios:
            sobol_frames.append(
                run_sobol(
                    temperature, params, scenario, args.sobol_sample_size,
                    args.sobol_replicates, args.seed,
                )
            )
        pd.concat(sobol_frames, ignore_index=True).to_csv(
            output / "sobol_indices_with_confidence.csv", index=False
        )
    print(f"TEFI analysis complete: {output}")


if __name__ == "__main__":
    main()
