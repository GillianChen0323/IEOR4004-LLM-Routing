# M5 data — Results, Sensitivity and What-If Analysis

This folder provides a reproducible implementation of **all five M5 analysis areas**: spending-budget sensitivity, cost sensitivity and the joint budget–cost grid, switching-penalty sensitivity, increased coding demand, and alternative budget formulations. It reproduces the numerical results in the team's [M5 Overleaf project](https://www.overleaf.com/project/6af11fa6c2b88b3db00493a0), inspected on December 6, 2026.

The implementation was reconstructed from the documented report and the audited M4 model at commit `62dc78ec306dbad60ce68cf133eeed23a8d2deb3`. It does not claim to recover a previously unavailable original M5 script. The figures are regenerated from the new solver's actual results; their layout may differ from the report's images. M4 files at the repository root are retained.

## Run

From the repository root, use an isolated environment. Python **3.14.2** was tested.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r "m5 data/requirements.txt"
python "m5 data/run_analysis.py"
python "m5 data/test_model.py"
```

SciPy includes the HiGHS LP solver. **No Gurobi license, model API key, or live LLM call is needed.** The historical input data already reside in `../data/routerbench_selected.csv`; keep this folder inside a full clone of the repository. All paths are resolved relative to the scripts, so the runner also works from another working directory. `--out PATH`, `--figures PATH`, `--repo-root PATH`, and `--no-plots` are available. The first Matplotlib run may build a font cache.

## Files and report mapping

| File | Purpose |
| --- | --- |
| `m5_model.py` | Data preparation, caps, and the LP using SciPy/HiGHS |
| `run_analysis.py` | All sweeps, scenario experiments, input snapshots, thresholds, and numerical checks |
| `plot_results.py` | Six figures, each saved as PNG and PDF |
| `test_model.py` | Eight mathematical and regression tests |
| `inputs/` | Exact split, scenario coefficients, held-out coefficients, simulated demand, config, and provenance |
| `results/budget_sweep.csv` | Section 2 / Table 1: vary α, holding λ = 10 and β = 0.10 |
| `results/cost_sweep.csv`, `joint_grid.csv` | Section 3 / Table 2: vary λ; jointly vary α and λ |
| `results/switching_sweep.csv` | Section 4 / Table 3: vary β, holding α = 0.30 and λ = 10 |
| `results/demand_what_if.csv` | Section 5 / Table 4: period-2 coding demand +25% and +50%, frozen versus scaled caps |
| `results/budget_comparison.csv` | Section 6 / Table 5: M4, equal-per-scenario, single dollar cap, and M3 references |
| `results/allocation_comparison.csv` | Detailed volumes and routing shares for comparison and demand cases |
| `results/budget_utilization.csv`, `budget_schedule.csv` | Every scenario's cap/spend/slack and expected cap schedules |
| `results/thresholds.csv` | Numerical feasibility bracket, spending plateau, switching threshold, quality-per-dollar thresholds |
| `results/report_checks.csv` | 98 comparisons against reported table values at their displayed precision |
| `results/solve_checks.csv` | Status and direct constraint/objective checks for all 307 solves |
| `results/case_summaries.json` | Detailed selected-case objectives, constraints, and binding-budget duals |
| `results/validation.json`, `run_metadata.json` | Validation summary, exact package versions, source hashes, and provenance |
| `figures/` | Six report-corresponding PNG/PDF pairs |
| `SHA256SUMS.json` | SHA-256 hashes of the delivered files, excluding this manifest itself |

## Data and model

The source is the historical [RouterBench 0-shot dataset](https://huggingface.co/datasets/withmartian/routerbench). The original 36,497 rows are filtered to 2,361 selected rows; removing two duplicate prompts leaves **2,359** matched observations for GPT-3.5, GPT-4, and Mixtral across math, coding, commonsense, and reasoning. The repository's provenance file records the exact source hashes and task mappings. Data citations remain in the root `REFERENCES.txt` and `references.bib`.

The stratified 70/30 split uses seed 4004, yielding **1,649 calibration and 710 held-out observations**. Five paired bootstrap samples are drawn only from calibration observations. The original category order and RNG draw order are preserved and checked against the committed M4 split and scenario CSVs.

Held-out category counts define **710 total simulated demand across all four six-hour periods**, not 710 per period. Coding assigns 45% to period 2 and divides the rest equally across periods 1, 3 and 4; other categories are uniform. These are planning scenarios, not measured arrival data. Held-out score/cost estimates are evaluated after optimization; they do not enter the LP objective or constraints. After sensitivity review they should not be described as an untouched final test set.

One scenario-independent allocation `x[k,m,t]` serves all demand. The objective is expected benchmark error-score loss plus λ times expected historical API spending and β times demand-weighted L1 change in consecutive routing shares. Scores may be fractional; “expected error count” is retained as a field name for compatibility with M4 and means **error-score loss**, not necessarily a count of observed incorrect answers.

All LPs enforce demand fulfillment, nonnegative allocation/change variables, and the share-change defining equations. Every one of the five sampled budget constraints is enforced; constraints are not imposed only on their mean. Demand is known and positive, making the ratio coefficients constant and the problem linear. Switching is calculated directly from `x/d`, including when β = 0, where unpenalized auxiliary variables need not be minimal. Half the share L1 distance is a redistribution proxy, not a count of requests moved.

The budget alternatives are:

- **M4 total:** each period/scenario's cap is α times that workload's all-GPT-4 cost.
- **Frozen demand experiment:** retain the original M4 dollar caps when coding demand grows.
- **Scaled demand experiment:** recompute the M4 caps for the changed workload.
- **Equal per scenario:** divide each scenario's original daily allowance equally among periods; caps still differ by scenario.
- **Single dollar cap:** use one scalar in every period and scenario, equal to the expected original daily allowance divided by four (about USD 0.1223).
- **Per-model reference:** retain M3's model-specific budget at α = 0.30 with M4 share switching for the utilization comparison. The separate `m3_original` reference uses α = 0.70, β = 0.02, and volume switching.

M4 and the two fixed alternatives have the same **expected allowed daily spend**, USD 0.4891591368. Equal-per-scenario also preserves each scenario's daily allowance, while the single cap preserves only its expectation. Per-model references have a different cap construction and are not advertised as having that same allowance. Equal allowed spending does not imply equal realized spending.

## Verified results

The delivered run used Python 3.14.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, and Matplotlib 3.11.2.

- All **98 / 98 report precision checks** pass.
- The M4 objective is **174.9566254896**, agreeing with the committed M4 result to better than 1e-7.
- The budget feasibility threshold is approximately **α = 0.03180724**; 0.03 is infeasible and 0.033 is feasible.
- Spending plateaus at approximately **α = 0.36182709** for λ = 10, β = 0.10.
- The base-budget switching policy changes at approximately **β = 0.03304969**.
- The runner performs 307 solves: 287 optimal and 20 deliberately infeasible tight-budget/threshold solves. Every optimal solve is checked directly for demand, budget, equality, nonnegativity, and objective reconstruction.
- Eight tests cover a toy binding-budget LP and dual sign, demand-driven volume versus share switching, β = 0 switching evaluation, infeasibility and frozen caps, fixed-cap conservation, invalid inputs, exact M4 inputs, and the M4 baseline.

### Table 5 objective clarification

The report labels its objective row “same weights,” but its final single-cap column uses **β = 0**, unlike β = 0.10 in the preceding columns. The CSV preserves the correctly reproduced own-weight value **166.4286628544**, and separately exports `objective_common_lambda10_beta0.1`, which is **168.3909917605** for that plan. Use the common-weight column for a consistent objective comparison. The original M3 volume-switching reference also differs in formulation and should not be ranked directly by its original objective.

Rolling-horizon demand forecasting is described in the report as future work and is not presented as an implemented M5 experiment. This package reproduces the documented fixed-horizon analyses.

AI assistance was used to reconstruct the code, produce plots, and check numerical consistency. The student authors should understand and verify the implementation before submission.
