"""Portable LP model for the M5 LLM routing experiments.

The data preparation and M4 formulation are adapted from ../router_model.py,
GillianChen0323/IEOR4004-LLM-Routing, commit
62dc78ec306dbad60ce68cf133eeed23a8d2deb3. The original category order and NumPy
random-number draw order are retained so that its calibration/bootstrap inputs
are reproduced exactly. SciPy's bundled HiGHS solver needs no Gurobi license.
All scores and costs are historical RouterBench observations; no API is called.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parent.parent
TOTAL_BUDGET_MODES = {"total", "equal_per_scenario", "single_cap"}


def _nonnegative_scalar(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def validate_parameters(P):
    """Validate shapes, units' ranges and the positive-demand assumption."""
    q, c = np.asarray(P["q"], float), np.asarray(P["c"], float)
    d, p = np.asarray(P["d"], float), np.asarray(P["p"], float)
    if q.ndim != 3 or any(n == 0 for n in q.shape) or c.shape != q.shape:
        raise ValueError("q and c must have the same nonempty (category, model, scenario) shape")
    K, M, S = q.shape
    if d.ndim != 2 or d.shape[0] != K or d.shape[1] == 0:
        raise ValueError("d must have nonempty (category, period) shape")
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("quality scores must be finite and between 0 and 1")
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("costs must be finite and nonnegative")
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("demand must be finite and strictly positive in every period")
    if p.shape != (S,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError("scenario probabilities must be nonnegative and sum to one")
    for name in ("qh", "ch"):
        a = np.asarray(P[name], float)
        if a.shape != (K, M) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"{name} must be a finite, nonnegative (category, model) array")
        if name == "qh" and (a > 1).any():
            raise ValueError("held-out quality must be between 0 and 1")
    if not isinstance(P["ref"], (int, np.integer)) or not 0 <= P["ref"] < M:
        raise ValueError("ref must identify one of the models")
    if len(P["cats"]) != K or len(P["models"]) != M:
        raise ValueError("category/model labels do not match the coefficient shapes")
    return K, M, S, d.shape[1]


def load_parameters(repo_root=ROOT):
    """Reproduce M4's stratification, paired bootstraps and simulated periods.

    The input CSV hash is checked before reading. Splitting and then drawing all
    five bootstraps *inside each category* preserves the original RNG sequence.
    """
    repo_root = Path(repo_root)
    config = json.loads((repo_root / "config.json").read_text())
    provenance = json.loads((repo_root / "data/provenance.json").read_text())
    csv_path = repo_root / "data/routerbench_selected.csv"
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != provenance["selected_csv_sha256"]:
        raise ValueError("Selected CSV hash does not match data/provenance.json")
    df = pd.read_csv(csv_path)
    models = list(config["models"])
    cats = ["math", "coding", "commonsense", "reasoning"]
    score_cols, cost_cols = models, [m + "|total_cost" for m in models]
    scores, costs = df[score_cols].to_numpy(float), df[cost_cols].to_numpy(float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid source scores")
    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Invalid source costs")
    if not df.sample_id.is_unique or set(df.category) != set(cats):
        raise ValueError("Source sample IDs or category set are invalid")
    K, M, T, S = len(cats), len(models), config["periods"], config["scenarios"]
    fraction, spike = config["calibration_fraction"], config["coding_period2_share"]
    if T != 4 or S <= 0 or not 0 < fraction < 1 or not 0 < spike < 1:
        raise ValueError("Invalid calibration/bootstrap/period configuration")
    rng = np.random.default_rng(config["seed"])
    q = np.zeros((K, M, S))
    cost = q.copy()
    qh, ch = np.zeros((K, M)), np.zeros((K, M))
    d, split, counts = np.zeros((K, T)), [], []
    for k, cat in enumerate(cats):
        rows = df[df.category == cat].copy()
        ids = rng.permutation(len(rows))
        n = int(np.floor(len(rows) * fraction))
        if not 0 < n < len(rows):
            raise ValueError("Every category needs calibration and held-out observations")
        train, test = rows.iloc[ids[:n]], rows.iloc[ids[n:]]
        for label, part in [("calibration", train), ("heldout", test)]:
            split.extend({"sample_id": v, "category": cat, "split": label} for v in part.sample_id)
        counts.append({"category": cat, "total": len(rows), "calibration": len(train), "heldout": len(test)})
        for s in range(S):
            boot = train.iloc[rng.integers(0, len(train), size=len(train))]
            q[k, :, s] = boot[score_cols].mean().to_numpy()
            cost[k, :, s] = boot[cost_cols].mean().to_numpy()
        qh[k], ch[k] = test[score_cols].mean().to_numpy(), test[cost_cols].mean().to_numpy()
        shares = np.full(T, 1 / T)
        if cat == "coding":
            shares = np.array([(1 - spike) / 3, spike, (1 - spike) / 3, (1 - spike) / 3])
        d[k] = len(test) * shares
    P = dict(q=q, c=cost, d=d, qh=qh, ch=ch, cats=cats, models=models,
             counts=counts, split=split, p=np.full(S, 1 / S),
             ref=models.index(config.get("reference_model", "gpt-4-1106-preview")))
    validate_parameters(P)
    if not np.isclose(d.sum(), sum(x["heldout"] for x in counts)):
        raise ValueError("Simulated demand does not equal total held-out workload")
    return P


def build_caps(P, alpha=.3, mode="total", reference_demand=None, fixed_cap=None):
    """Build caps; use reference_demand to freeze the budget to another workload.

    total: T x S, alpha times all-reference-model spend in each period/scenario.
    per_model: M x T x S, legacy M3 model-specific caps.
    equal_per_scenario: each scenario's original daily budget divided over T.
    single_cap: one scalar (the expected original daily budget / T), repeated.
    fixed_cap overrides total-like modes with a user-supplied dollar cap per period.
    Passing an explicit caps array to solve freezes it without rebuilding it.
    """
    K, M, S, T = validate_parameters(P)
    alpha = _nonnegative_scalar(alpha, "alpha")
    if mode not in TOTAL_BUDGET_MODES | {"per_model"}:
        raise ValueError(f"Unknown budget mode: {mode}")
    d = np.asarray(P["d"] if reference_demand is None else reference_demand, float)
    if d.shape != (K, T) or not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("reference_demand must have the same positive (category, period) shape as d")
    if fixed_cap is not None:
        if mode == "per_model":
            raise ValueError("fixed_cap is a total-spend cap, not a per-model cap")
        return np.full((T, S), _nonnegative_scalar(fixed_cap, "fixed_cap"))
    c = np.asarray(P["c"], float)
    if mode == "per_model":
        return alpha * np.einsum("kms,kt->mts", c, d)
    total = alpha * np.einsum("ks,kt->ts", c[:, P["ref"], :], d)
    if mode == "total":
        return total
    equal = np.broadcast_to(total.sum(axis=0)[None, :] / T, (T, S)).copy()
    if mode == "equal_per_scenario":
        return equal
    return np.full((T, S), float(total.sum(axis=0) @ np.asarray(P["p"], float)) / T)


def _validated_caps(P, caps, budget_mode):
    K, M, S, T = validate_parameters(P)
    if budget_mode not in TOTAL_BUDGET_MODES | {"per_model"}:
        raise ValueError(f"Unknown budget mode: {budget_mode}")
    caps = np.asarray(caps, float)
    shape = (M, T, S) if budget_mode == "per_model" else (T, S)
    if caps.shape != shape or not np.isfinite(caps).all() or (caps < 0).any():
        raise ValueError(f"caps must be finite and nonnegative, with shape {shape}")
    return caps


def switching_measure(X, d, mode="share"):
    """Calculate actual L1 variation from allocations, including when beta=0.

    Share L1 is weighted by current-period demand. Half this distance is a
    redistribution proxy; neither measure counts unique rerouted requests.
    """
    X, d = np.asarray(X, float), np.asarray(d, float)
    if mode == "volume":
        return float(np.abs(np.diff(X, axis=2)).sum())
    if mode == "share":
        return float((d[:, None, 1:] * np.abs(np.diff(X / d[:, None, :], axis=2))).sum())
    raise ValueError(f"Unknown switching mode: {mode}")


def budget_spend(P, X, budget_mode="total"):
    """Spend in each constrained cell, in the same shape as its caps array."""
    if budget_mode == "per_model":
        return np.einsum("kms,kmt->mts", P["c"], X)
    if budget_mode in TOTAL_BUDGET_MODES:
        return np.einsum("kms,kmt->ts", P["c"], X)
    raise ValueError(f"Unknown budget mode: {budget_mode}")


def budget_rows(P, X, caps, budget_mode="total"):
    """JSON/CSV-ready budget checks; periods are 1-based, scenarios 0-based."""
    caps = _validated_caps(P, caps, budget_mode)
    spend = budget_spend(P, X, budget_mode)
    rows = []
    for key in np.ndindex(caps.shape):
        m, t, s = key if budget_mode == "per_model" else (None, *key)
        rows.append(dict(model=P["models"][m] if m is not None else "ALL",
                         period=t + 1, scenario=s, spend_usd=float(spend[key]),
                         cap_usd=float(caps[key]), slack_usd=float(caps[key] - spend[key])))
    return rows


def solve(P, alpha=.3, lam=10, beta=.1, budget_mode="total", caps=None, switch_mode="share"):
    """Solve the documented demand, budget and routing-change LP with HiGHS.

    Returns (JSON-safe result, allocation ndarray or None). Explicit caps are
    used verbatim; alpha is then metadata only. Scenario constraints apply to
    every scenario, while quality/cost in the objective use probabilities p.
    """
    K, M, S, T = validate_parameters(P)
    alpha, lam, beta = (_nonnegative_scalar(v, n) for v, n in
                        [(alpha, "alpha"), (lam, "lam"), (beta, "beta")])
    if switch_mode not in {"share", "volume"}:
        raise ValueError(f"Unknown switching mode: {switch_mode}")
    B = _validated_caps(P, build_caps(P, alpha, budget_mode) if caps is None else caps, budget_mode)
    q, c, d, p = (np.asarray(P[name], float) for name in ["q", "c", "d", "p"])
    nx, nw = K * M * T, K * M * (T - 1)
    nvar = nx + 2 * nw
    xi = np.arange(nx).reshape(K, M, T)
    wi = np.arange(nw).reshape(K, M, T - 1)
    obj = np.zeros(nvar)
    obj[:nx] = np.broadcast_to(np.einsum("kms,s->km", 1 - q + lam * c, p)[:, :, None], (K, M, T)).ravel()
    weights = np.ones((K, M, T - 1)) if switch_mode == "volume" else np.broadcast_to(d[:, None, 1:], (K, M, T - 1))
    obj[nx:nx + nw] = beta * weights.ravel()
    obj[nx + nw:] = beta * weights.ravel()
    Aeq, beq = [], []
    for k in range(K):
        for t in range(T):
            row = np.zeros(nvar)
            row[xi[k, :, t]] = 1
            Aeq.append(row)
            beq.append(d[k, t])
    for k in range(K):
        for m in range(M):
            for t in range(1, T):
                row = np.zeros(nvar)
                row[xi[k, m, t]] = 1 if switch_mode == "volume" else 1 / d[k, t]
                row[xi[k, m, t - 1]] = -1 if switch_mode == "volume" else -1 / d[k, t - 1]
                row[nx + wi[k, m, t - 1]] = -1
                row[nx + nw + wi[k, m, t - 1]] = 1
                Aeq.append(row)
                beq.append(0)
    Aub, bub, keys = [], [], list(np.ndindex(B.shape))
    for key in keys:
        row = np.zeros(nvar)
        if budget_mode == "per_model":
            m, t, s = key
            row[xi[:, m, t]] = c[:, m, s]
        else:
            t, s = key
            row[xi[:, :, t].ravel()] = c[:, :, s].ravel()
        Aub.append(row)
        bub.append(B[key])
    Aeq, beq, Aub, bub = map(np.asarray, [Aeq, beq, Aub, bub])
    # Historical query costs are tiny dollar amounts. Scaling only these rows
    # improves feasibility resolution near the tight M5 budget threshold.
    # Returned checks and shadow prices are converted back to dollars.
    budget_scale = 1e4
    fitted = linprog(obj, A_ub=Aub * budget_scale, b_ub=bub * budget_scale, A_eq=Aeq, b_eq=beq,
                     bounds=(0, None), method="highs",
                     options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(fitted.status, "solver_error")
    result = dict(status=status, solver="SciPy/HiGHS", solver_status=int(fitted.status),
                  solver_message=str(fitted.message), alpha=alpha, lambda_cost=lam, beta_switch=beta,
                  budget_mode=budget_mode, switch_mode=switch_mode, explicit_caps=caps is not None,
                  variables=nvar, constraints=len(beq) + len(bub))
    if not fitted.success:
        return result, None
    X = fitted.x[:nx].reshape(K, M, T)
    spend = budget_spend(P, X, budget_mode)
    error = float(np.einsum("kms,kmt,s->", 1 - q, X, p))
    api = float(np.einsum("kms,kmt,s->", c, X, p))
    share_change = switching_measure(X, d, "share")
    volume_change = switching_measure(X, d, "volume")
    variation = volume_change if switch_mode == "volume" else share_change
    objective = error + lam * api + beta * variation
    total = float(d.sum())
    heldout_error = float(np.einsum("km,kmt->", 1 - np.asarray(P["qh"]), X))
    heldout_cost = float(np.einsum("km,kmt->", np.asarray(P["ch"]), X))
    if budget_mode == "per_model":
        heldout_spend = np.einsum("km,kmt->mt", P["ch"], X)
        mean_budget = np.einsum("mts,s->mt", B, p)
    else:
        heldout_spend = np.einsum("km,kmt->t", P["ch"], X)
        mean_budget = np.einsum("ts,s->t", B, p)
    checks = dict(max_demand_residual=float(np.abs(X.sum(axis=1) - d).max()),
                  max_calibration_budget_violation_usd=float(max(0, (spend - B).max())),
                  min_allocation=float(X.min()),
                  max_equality_residual=float(np.abs(Aeq @ fitted.x - beq).max()),
                  objective_reconstruction_gap=float(abs(objective - fitted.fun)))
    if (checks["max_demand_residual"] > 1e-6 or checks["max_calibration_budget_violation_usd"] > 1e-7
            or checks["min_allocation"] < -1e-7 or checks["max_equality_residual"] > 1e-6
            or checks["objective_reconstruction_gap"] > 1e-5):
        raise RuntimeError(f"Optimal solution failed direct validation: {checks}")
    binding = [dict(key=list(map(int, key)), slack_usd=float(B[key] - spend[key]),
                    shadow_price_loss_per_usd=float(-fitted.ineqlin.marginals[i] * budget_scale))
               for i, key in enumerate(keys) if B[key] - spend[key] < 1e-7]
    result.update(objective=objective, expected_error_count=error, expected_api_usd=api,
                  switching_measure=variation, allocation_L1_change=volume_change,
                  routing_share_L1_change=share_change, minimum_redistribution_proxy=share_change / 2,
                  binding_budgets=binding, expected_accuracy=1 - error / total,
                  heldout_expected_accuracy=1 - heldout_error / total,
                  heldout_expected_api_usd=heldout_cost,
                  heldout_max_excess_over_mean_budget_usd=float(max(0, (heldout_spend - mean_budget).max())),
                  total_demand=total, checks=checks)
    return result, X
