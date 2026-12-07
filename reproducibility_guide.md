# Reproducibility Guide: IEOR4004-LLM-Routing

**Author:** Team 32 T  
**Repository:** [GillianChen0323/IEOR4004-LLM-Routing](https://github.com/GillianChen0323/IEOR4004-LLM-Routing)

This is the reproducibility guide for the Multi-Period Stochastic Linear Program for LLM Query Routing experiments, tests, and outputs in [GillianChen0323/IEOR4004-LLM-Routing](https://github.com/GillianChen0323/IEOR4004-LLM-Routing), with all experiments relying on historical RouterBench data. No live LLM API calls or external API keys are required.

## Setup and Environment

1. **Package Installation:** Python 3.12 is recommended. Install all required packages from the repository root:
   ```bash
   python --version
   python -m pip install -r requirements.txt
   ```
   `requirements.txt` and `environment.txt` contain package versions and environment specifications.

2. **The Optimization Solver:** `router_model.py` formulates a 120-variable Linear Program (LP) consisting of 48 routing variables and 72 auxiliary variables subject to 72 constraints (16 demand constraints, 20 budget constraints, and 36 coupling constraints). It solves using Gurobi and cross-checks solutions against HiGHS.

3. **Repository Layout:** Clone or unpack the repository with all directories intact, including `m5 data/`. `data/provenance.json` records the original RouterBench SHA-256 hash and compact CSV hash. File paths in the scripts are written relative to the repository.

## Data Preparation, Splits, and Scenarios

* **Dataset and Filtering:** Data is RouterBench 0-shot (`https://huggingface.co/datasets/withmartian/routerbench`), starting from 36,497 source rows, filtering to 2,361 rows, removing 2 exact duplicate prompts, and retaining 2,359 rows.

* **Benchmark-to-Category Mapping:**

  | Routing Category | RouterBench Source Benchmark(s) |
  | :--- | :--- |
  | `math` | `mmlu-elementary-mathematics` |
  | `coding` | `mbpp` |
  | `commonsense` | `winogrande` |
  | `reasoning` | `mmlu-formal-logic` + `mmlu-logical-fallacies` |

  *Note:* `mixtral-8x7b` corresponds to the source column `mistralai/mixtral-8x7b-chat`.

* **Optional Data Rebuild:** To verify the dataset locally from source, run:
  ```bash
  python rebuild_data.py
  ```

* **Train/Test Split, Scenarios, and Workload Periods:**
  * **Split:** 70/30 calibration/heldout split with seed `4004` (1,649 calibration rows and 710 heldout rows).
  * **Scenarios:** Five paired bootstrap scenarios constructed using calibration scores and costs only.
  * **Periods:** Demand simulated for 4 periods from heldout category counts: 45% volume for `coding` in period 2, splitting the remaining 55% evenly across periods 1, 3, and 4. All other categories are distributed uniformly across periods.

## Step-by-Step Execution Workflow

### Step 1: Run M4 Tests
From the repository root, run the M4 test suite first to confirm solver and formulation behavior:
```bash
python test_model.py
```

### Step 2: Solve the M4 Routing Model
From the repository root, execute `router_model.py` to solve the optimization model and write outputs to `results/`:
```bash
python router_model.py --out results
```
This generates routing allocations, budget compliance checks with shadow prices, baseline comparisons, scenario coefficients, split identifiers, LP and solution files, a sensitivity preview, and oracle evaluation inside `results/`.

### Step 3: Run M5 Analysis
Change into the `m5 data/` directory and run the analysis script followed by the M5 test suite:
```bash
cd "m5 data"
python run_analysis.py
python test_model.py
```
The `m5 data/` directory also houses six generated figure assets in both PNG and PDF formats.

## Model Configuration and Reference Benchmarks

* **Default Operating Parameters:**
  * $\alpha = 0.30$: Per-period total spend cap set to at most 30% of all-GPT-4 spend.
  * $\lambda = 10$: Cost-to-loss trade-off weight (loss units per USD).
  * $\beta = 0.10$: Switching penalty weight (loss units per demand-weighted $L_1$ routing-change unit).

* **Formulation Modes:**
  * `budget_mode="total"`: Uses a single budget cap per period and scenario on total spend relative to all-GPT-4 spend ($B_{ts} = \alpha \sum_k d_{kt} c_{k,\mathrm{GPT-4},s}$), preventing the M3 `"per_model"` anomaly where tightening $\alpha$ can allow total spend to increase.
  * `switch_mode="share"`: Penalizes changes in routing shares ($x_{kmt}/d_{kt}$) weighted by demand $d_{kt}$. To reproduce the earlier M4 draft objective of `167.145453` under M3 `"volume"` semantics, invoke:
    ```python
    solve(P, 0.70, 10, 0.02, budget_mode="per_model", switch_mode="volume")
    ```
  * `budget_mode="fixed"` (commented-out): The block is an inactive prototype. In the M5 model, fixed per-period dollar caps are built with `build_caps(..., fixed_cap=...)` and passed into `solve(..., caps=...)` for the M5 hybrid formulation. `total`, `equal_per_scenario`, and `single_cap` modes are supported, while `solve` itself does not take `fixed_cap` directly.

* **Reference Numerical Results (Base Run, $\alpha = 0.30, \lambda = 10, \beta = 0.10$):**
  * **Objective Value:** `174.956625`
  * **Calibration Performance:** Expected calibration score of `0.759095` and expected spend of `$0.391` (24% of all-GPT-4 spend).
  * **Heldout Performance:** Heldout weighted expected score of `0.746779` compared to `0.763380` for all-GPT-4. Unconstrained hindsight quality oracle serves as a quality upper bound and ignores budget limits, cost, and switching penalties.
  * **Routing Plan and Switching Sensitivity:** Under base settings ($\beta = 0.10$), `coding` routes to GPT-3.5, `math` and `commonsense` route to GPT-4, and `reasoning` splits 20% GPT-4 / 80% Mixtral. Setting $\beta = 0$ shifts `reasoning` to 100% GPT-4 in period 2 only, yielding a routing-change $L_1$ of `69.4` (minimum redistribution proxy `34.7`) and reducing expected errors by `2.5`.