"""Plot the six M5 sensitivity figures from the generated result CSVs.

All plotted result values come from CSVs; reference lines mark the M4 base
settings. Run this after run_analysis.py, or use
``python plot_results.py --results results --figures figures``.
"""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


BLUE = "#355F8D"
TEAL = "#268278"
ORANGE = "#C57437"
GRAY = "#687482"
MODEL_COLORS = (BLUE, TEAL, ORANGE)
ROOT = Path(__file__).resolve().parent


def _read(folder, name, columns):
    path = Path(folder) / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing M5 result file: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{path.name} has no result rows")
    return frame


def _optimal(frame, columns):
    frame = frame.copy()
    if "status" in frame:
        # The M5 solver records strings; older imported solver outputs may use 0.
        statuses = frame["status"].astype(str).str.lower()
        frame = frame[statuses.isin(("optimal", "0", "0.0"))]
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=list(columns))
    frame = frame[np.isfinite(frame[list(columns)].to_numpy(float)).all(axis=1)]
    if frame.empty:
        raise ValueError(f"No optimal finite rows available for {', '.join(columns)}")
    return frame


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DFE4E8", linewidth=0.7)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)


def _save(fig, out, stem):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor="white")
        fig.savefig(
            out / f"{stem}.pdf",
            bbox_inches="tight",
            facecolor="white",
            metadata={"CreationDate": None, "ModDate": None},
        )
    finally:
        plt.close(fig)


def plot_budget_sensitivity(frame, out):
    frame = _optimal(frame, ("alpha", "expected_error_count", "expected_api_usd"))
    frame = frame.sort_values("alpha")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), constrained_layout=True)
    specs = (
        ("expected_error_count", "Expected error-score loss", BLUE, "Quality loss falls as the cap rises"),
        ("expected_api_usd", "Expected API spend (USD)", TEAL, "Spending eventually plateaus"),
    )
    for ax, (metric, ylabel, color, title) in zip(axes, specs):
        ax.plot(frame.alpha, frame[metric], color=color, linewidth=2)
        ax.axvline(0.30, color=GRAY, linestyle="--", linewidth=1, label="M4 base: α = 0.30")
        _style(ax, "Budget share α", ylabel, title)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, out, "budget_sensitivity")


def plot_cost_budget_interaction(cost, joint, out):
    cost = _optimal(cost, ("lambda_cost", "expected_error_count"))
    cost = cost.sort_values("lambda_cost")
    joint = _optimal(joint, ("alpha", "lambda_cost", "expected_accuracy"))
    if joint.duplicated(["alpha", "lambda_cost"]).any():
        raise ValueError("joint_grid.csv contains duplicate (alpha, lambda_cost) cells")
    grid = joint.pivot(index="alpha", columns="lambda_cost", values="expected_accuracy").sort_index()
    grid = grid.reindex(sorted(grid.columns), axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), constrained_layout=True)
    axes[0].plot(cost.lambda_cost, cost.expected_error_count, marker="o", markersize=3, color=BLUE)
    axes[0].set_xscale("symlog", linthresh=10)
    axes[0].axvline(10, color=GRAY, linestyle="--", linewidth=1, label="M4 base: λ = 10")
    _style(axes[0], "Cost weight λ (loss units / USD)", "Expected error-score loss", "Cost preferences change the selected plan")
    axes[0].legend(frameon=False, fontsize=8)
    image = axes[1].imshow(
        np.ma.masked_invalid(grid.to_numpy(float) * 100),
        origin="lower",
        aspect="auto",
        cmap="YlGnBu",
        interpolation="nearest",
    )
    axes[1].set_xticks(range(len(grid.columns)), [f"{v:g}" for v in grid.columns], rotation=60, ha="right")
    axes[1].set_yticks(range(len(grid.index)), [f"{v:.2f}" for v in grid.index])
    axes[1].set_xlabel("Cost weight λ (discrete tested settings)")
    axes[1].set_ylabel("Budget share α")
    axes[1].set_title("Joint budget–cost grid", loc="left", fontsize=11, fontweight="bold", pad=10)
    cb = fig.colorbar(image, ax=axes[1], shrink=0.9)
    cb.set_label("Calibration expected score (%)")
    _save(fig, out, "cost_budget_interaction")


def plot_switching_sensitivity(frame, out):
    frame = _optimal(frame, ("beta_switch", "expected_error_count", "switching_measure"))
    frame = frame.sort_values("beta_switch")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), constrained_layout=True)
    for ax, metric, ylabel, color in (
        (axes[0], "expected_error_count", "Expected error-score loss", BLUE),
        (axes[1], "switching_measure", "Demand-weighted routing-share L1", TEAL),
    ):
        ax.plot(frame.beta_switch, frame[metric], marker="o", markersize=3, color=color)
        ax.set_xscale("symlog", linthresh=0.04)
        ax.axvline(0.10, color=GRAY, linestyle="--", linewidth=1, label="M4 base: β = 0.10")
        _style(ax, "Switching penalty β", ylabel)
    axes[0].set_title("Quality gain from allowing routing changes", loc="left", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_title("A policy threshold favors stable shares", loc="left", fontsize=11, fontweight="bold", pad=10)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, out, "switching_sensitivity")


def plot_demand_what_if(frame, out):
    required = ("coding_growth", "expected_accuracy", "heldout_expected_accuracy", "expected_api_usd")
    frame = _optimal(frame, required)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    policies = (("frozen", "Frozen caps", "--", "o"), ("scaled", "Workload-scaled caps", "-", "s"))
    for policy, label, line, marker in policies:
        rows = frame[frame.policy == policy].sort_values("coding_growth")
        if rows.empty:
            raise ValueError(f"demand_what_if.csv has no {policy!r} policy rows")
        for metric, name, color in (
            ("expected_accuracy", "Calibration", BLUE),
            ("heldout_expected_accuracy", "Held-out", TEAL),
        ):
            axes[0].plot(rows.coding_growth, rows[metric], linestyle=line, marker=marker, color=color,
                         markersize=4, markerfacecolor="white" if policy == "frozen" else color,
                         label=f"{name}; {label.lower()}")
        axes[1].plot(rows.coding_growth, rows.expected_api_usd, linestyle=line, marker=marker,
                     markersize=5, markerfacecolor="white" if policy == "frozen" else ORANGE,
                     color=ORANGE, label=label)
    for ax in axes:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(sorted(frame.coding_growth.unique()))
        _style(ax, "Growth in period-2 coding demand")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes[0].set_ylabel("Expected benchmark score")
    axes[0].set_title("Task mix lowers the aggregate score", loc="left", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_ylabel("Expected API spend (USD)")
    axes[1].set_title("API spending under each cap policy", loc="left", fontsize=11, fontweight="bold", pad=10)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Coincident lines indicate equal results, not missing observations.", fontsize=8, color=GRAY)
    _save(fig, out, "demand_what_if")


def plot_budget_utilization(frame, out):
    frame = _optimal(frame, ("period", "spend_usd", "cap_usd"))
    if (frame.cap_usd <= 0).any():
        raise ValueError("Budget-utilization plot requires strictly positive caps")
    frame["utilization"] = frame.spend_usd / frame.cap_usd
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    cases = (("per_model_alpha0.3", "Per-model caps (M3 budget)"),
             ("m4_base", "Demand-scaled total caps (M4)"),
             ("single_cap_beta0.1", "Single fixed cap per period"))
    for ax, (case, title) in zip(axes, cases):
        rows = frame[frame.case.str.lower() == case.lower()]
        _style(ax, "Period", "Budget utilization" if ax is axes[0] else None, title)
        # Keep all model labels above the plotting region, clear of binding bars.
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=32)
        ax.axhline(1, color=GRAY, linestyle="--", linewidth=1)
        ax.set_xticks([1, 2, 3, 4])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(0, max(1.12, float(rows.utilization.max()) * 1.1) if not rows.empty else 1.12)
        if rows.empty:
            # The per-model case can be omitted when it is infeasible in a modified configuration.
            ax.text(0.5, 0.5, "No feasible result supplied", transform=ax.transAxes,
                    ha="center", color=GRAY, fontsize=9)
            continue
        models = list(rows.model.unique())
        for index, model in enumerate(models):
            worst = rows[rows.model == model].groupby("period", sort=True).utilization.max()
            offset = (index - (len(models) - 1) / 2) * (0.7 / len(models))
            label = {"gpt-3.5-turbo-1106": "GPT-3.5", "gpt-4-1106-preview": "GPT-4",
                     "mistralai/mixtral-8x7b-chat": "Mixtral", "ALL": "All models"}.get(str(model), str(model))
            ax.bar(worst.index.to_numpy() + offset, worst.to_numpy(), width=0.68 / len(models),
                   color=MODEL_COLORS[index % len(MODEL_COLORS)], label=label)
        ax.legend(frameon=False, fontsize=7.5, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), ncol=min(3, len(models)), borderaxespad=0.4)
    fig.supxlabel("Maximum utilization across the five cost scenarios, separately for each period and cap.",
                  fontsize=8, color=GRAY)
    _save(fig, out, "budget_utilization")


def plot_fixed_budget_what_if(schedule, allocation, comparison, out):
    schedule = _optimal(schedule, ("period", "mean_cap_usd"))
    allocation = _optimal(allocation, ("period", "routing_share"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    cases = (("m4_base", "Workload-scaled cap", BLUE),
             ("equal_per_scenario", "Equal-period cap", TEAL))
    for index, (case, label, color) in enumerate(cases):
        caps = schedule[schedule.case == case].sort_values("period")
        shares = allocation[(allocation.case == case) & (allocation.category == "reasoning") &
                            (allocation.model == "gpt-4-1106-preview")].sort_values("period")
        if caps.empty or shares.empty:
            raise ValueError(f"Fixed-budget comparison is missing cap schedule or reasoning routing for {case}")
        axes[0].bar(caps.period + (index - 0.5) * 0.34, caps.mean_cap_usd, width=0.32, label=label, color=color)
        axes[1].plot(shares.period, shares.routing_share, marker="o" if index == 0 else "s", label=label,
                     linewidth=2, color=color)
    for ax in axes:
        _style(ax, "Six-hour period")
        ax.set_xticks([1, 2, 3, 4])
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Mean spending cap (USD)")
    axes[0].set_title("The same daily allowance is redistributed", loc="left", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_ylabel("Reasoning queries routed to GPT-4")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Reasoning routes under each cap policy", loc="left", fontsize=11, fontweight="bold", pad=10)
    selected = comparison[comparison.case.isin([v[0] for v in cases])].set_index("case")
    if set(v[0] for v in cases).issubset(selected.index):
        if selected.index.has_duplicates:
            raise ValueError("budget_comparison.csv contains duplicate comparison case names")
        a = selected.loc["m4_base", "expected_api_usd"]
        b = selected.loc["equal_per_scenario", "expected_api_usd"]
        fig.supxlabel(f"Realized expected spend: M4 USD {a:.4f}; equal per scenario USD {b:.4f}. A shared allowance is not equal realized spending.",
                      fontsize=8, color=GRAY)
    _save(fig, out, "fixed_budget_what_if")


def plot_all(results_dir, figures_dir):
    """Generate paired PNG/PDF artifacts for all six M5 report figure topics."""
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    metrics = ("expected_error_count", "expected_api_usd", "expected_accuracy", "heldout_expected_accuracy")
    tables = {
        "budget": _read(results_dir, "budget_sweep.csv", ("alpha", *metrics)),
        "cost": _read(results_dir, "cost_sweep.csv", ("lambda_cost", *metrics)),
        "joint": _read(results_dir, "joint_grid.csv", ("alpha", "lambda_cost", "expected_accuracy")),
        "switch": _read(results_dir, "switching_sweep.csv", ("beta_switch", "switching_measure", *metrics)),
        "demand": _read(results_dir, "demand_what_if.csv", ("coding_growth", "policy", "total_demand", *metrics)),
        "comparison": _read(results_dir, "budget_comparison.csv", ("case", "alpha", "beta_switch", *metrics)),
        "utilization": _read(results_dir, "budget_utilization.csv", ("case", "model", "period", "scenario", "spend_usd", "cap_usd", "slack_usd")),
        "allocation": _read(results_dir, "allocation_comparison.csv", ("case", "category", "model", "period", "allocated_prompts", "demand", "routing_share")),
        "schedule": _read(results_dir, "budget_schedule.csv", ("case", "period", "mean_cap_usd")),
    }
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42}):
        plot_budget_sensitivity(tables["budget"], figures_dir)
        plot_cost_budget_interaction(tables["cost"], tables["joint"], figures_dir)
        plot_switching_sensitivity(tables["switch"], figures_dir)
        plot_demand_what_if(tables["demand"], figures_dir)
        plot_budget_utilization(tables["utilization"], figures_dir)
        plot_fixed_budget_what_if(tables["schedule"], tables["allocation"], tables["comparison"], figures_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    plot_all(args.results, args.figures)
