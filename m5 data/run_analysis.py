"""Reproduce all M5 sensitivity and what-if analyses using historical M4 data.

Run from any directory: python "m5 data/run_analysis.py"
The five sampled constraints are enforced individually; held-out scores are
evaluation only. No Gurobi installation, live LLM API, or API key is required.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd

from m5_model import load_parameters, build_caps, solve, budget_rows, budget_spend

HERE = Path(__file__).resolve().parent
M4_COMMIT = "62dc78ec306dbad60ce68cf133eeed23a8d2deb3"


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def flatten(result):
    return {k: v for k, v in result.items() if not isinstance(v, (dict, list))}


def allocation_rows(P, X, case):
    return [dict(case=case, category=cat, model=model, period=t + 1,
                 allocated_prompts=float(X[k, m, t]), demand=float(P['d'][k, t]),
                 routing_share=float(X[k, m, t] / P['d'][k, t]))
            for k, cat in enumerate(P['cats']) for m, model in enumerate(P['models'])
            for t in range(P['d'].shape[1])]


def export_inputs(P, repo, out):
    folder = out / 'inputs'
    folder.mkdir(parents=True, exist_ok=True)
    scenario = pd.DataFrame([
        dict(category=cat, model=model, scenario=s, quality=float(P['q'][k, m, s]),
             cost_usd=float(P['c'][k, m, s]), probability=float(P['p'][s]))
        for k, cat in enumerate(P['cats']) for m, model in enumerate(P['models'])
        for s in range(P['q'].shape[2])])
    scenario.to_csv(folder / 'scenario_parameters.csv', index=False)
    pd.DataFrame([dict(category=cat, period=t + 1, demand=float(P['d'][k, t]))
                  for k, cat in enumerate(P['cats']) for t in range(4)]).to_csv(folder / 'demand.csv', index=False)
    pd.DataFrame([dict(category=cat, model=model, quality=float(P['qh'][k, m]),
                       cost_usd=float(P['ch'][k, m]))
                  for k, cat in enumerate(P['cats']) for m, model in enumerate(P['models'])]).to_csv(
                      folder / 'heldout_parameters.csv', index=False)
    pd.DataFrame(P['counts']).to_csv(folder / 'split_counts.csv', index=False)
    split = pd.DataFrame(P['split'])
    split.to_csv(folder / 'split_manifest.csv', index=False)
    write_json(folder / 'config.json', json.loads((repo / 'config.json').read_text()))
    write_json(folder / 'data_provenance.json', json.loads((repo / 'data/provenance.json').read_text()))
    # Compare derived inputs against the committed M4 records, independently of
    # the LP and its solver, before interpreting any downstream sensitivity.
    old = pd.read_csv(repo / 'results/scenario_parameters.csv')
    keys = ['category', 'model', 'scenario']
    merged = scenario.merge(old, on=keys, validate='one_to_one', suffixes=('', '_m4'))
    if len(merged) != len(scenario) or len(old) != len(scenario):
        raise AssertionError('M4 coefficient rows differ')
    np.testing.assert_allclose(merged.quality, merged.quality_m4, atol=1e-12, rtol=0)
    np.testing.assert_allclose(merged.cost_usd, merged.cost_usd_m4, atol=1e-12, rtol=0)
    old_split = pd.read_csv(repo / 'results/split_manifest.csv')
    pd.testing.assert_frame_equal(split.sort_values('sample_id').reset_index(drop=True),
                                  old_split.sort_values('sample_id').reset_index(drop=True),
                                  check_dtype=False)
    a = set(split[split.split == 'calibration'].sample_id)
    b = set(split[split.split == 'heldout'].sample_id)
    if a & b or len(a | b) != 2359 or not np.isclose(P['d'].sum(), 710):
        raise AssertionError('Split disjointness or simulated workload check failed')
    return dict(m4_coefficients_match=True, m4_split_matches=True,
                calibration_heldout_disjoint=True, simulated_total_demand=710,
                calibration_observations=len(a), heldout_observations=len(b))


def report_checks(tables):
    """Regression checks against displayed M5 table values, at their precision."""
    rows = []
    def check(label, actual, reported, decimals):
        tolerance = 0.5 * 10 ** (-decimals) + 1e-8
        rows.append(dict(check=label, reported=reported, reproduced=float(actual),
                         absolute_difference=float(abs(actual - reported)), tolerance=tolerance,
                         passed=bool(abs(actual - reported) <= tolerance)))
    def metrics(label, row, expected):
        for key, value, decimals in expected:
            check(label + '.' + key, row[key], value, decimals)
    for alpha, loss, spend, calibration, heldout in [
        (.2,205.69,.2656,.7103,.7034), (.25,186.55,.3284,.7373,.7283),
        (.3,171.04,.3914,.7591,.7468), (.35,162.98,.4552,.7704,.7522),
        (.4,161.08,.4703,.7731,.7535), (1.,161.08,.4703,.7731,.7535)]:
        r=tables['budget_sweep'].loc[np.isclose(tables['budget_sweep'].alpha,alpha)].iloc[0]
        metrics(f'table1.alpha={alpha}', r, [('expected_error_count',loss,2),('expected_api_usd',spend,4),
                ('expected_accuracy',calibration,4),('heldout_expected_accuracy',heldout,4)])
    for lam, loss, spend, heldout in [(10,171.04,.3914,.7468),(150,173.57,.3714,.7451),
                                    (400,205.09,.2668,.7042),(1000,323.99,.0514,.5549)]:
        r=tables['cost_sweep'].loc[np.isclose(tables['cost_sweep'].lambda_cost,lam)].iloc[0]
        metrics(f'table2.lambda={lam}', r, [('expected_error_count',loss,2),('expected_api_usd',spend,4),
                                           ('heldout_expected_accuracy',heldout,4)])
    for beta, loss, spend, switch, heldout in [(0,168.55,.4112,69.41,.7485),(.035,171.04,.3914,0,.7468)]:
        r=tables['switching_sweep'].loc[np.isclose(tables['switching_sweep'].beta_switch,beta)].iloc[0]
        metrics(f'table3.beta={beta}', r, [('expected_error_count',loss,2),('expected_api_usd',spend,4),
                ('switching_measure',switch,2),('heldout_expected_accuracy',heldout,4)])
    for growth,total,loss,spend,calibration,heldout in [(0,710,171.04,.3914,.7591,.7468),
            (.25,724.4,175.88,.3963,.7572,.7442),(.5,738.8,180.72,.4011,.7554,.7417)]:
        for policy in ['frozen','scaled']:
            frame=tables['demand_what_if']
            r=frame.loc[np.isclose(frame.coding_growth,growth)&(frame.policy==policy)].iloc[0]
            metrics(f'table4.growth={growth}.{policy}',r,[('total_demand',total,1),('expected_error_count',loss,2),
                    ('expected_api_usd',spend,4),('expected_accuracy',calibration,4),('heldout_expected_accuracy',heldout,4)])
    for case,loss,spend,calibration,heldout,switch,obj in [
        ('m4_base',171.04,.3914,.7591,.7468,0,174.96),
        ('equal_per_scenario',163.10,.4543,.7703,.7522,14.09,169.05),
        ('single_cap_beta0.1',162.49,.4592,.7711,.7526,9.81,168.06),
        ('single_cap_beta0',161.78,.4648,.7721,.7530,19.62,166.43)]:
        r=tables['budget_comparison'].set_index('case').loc[case]
        metrics(f'table5.{case}',r,[('expected_error_count',loss,2),('expected_api_usd',spend,4),
                ('expected_accuracy',calibration,4),('heldout_expected_accuracy',heldout,4),
                ('switching_measure',switch,2),('objective',obj,2)])
    return pd.DataFrame(rows)


def run(repo, out, figures, plots=True):
    repo, out, figures = Path(repo).resolve(), Path(out).resolve(), Path(figures).resolve()
    out.mkdir(parents=True, exist_ok=True)
    P = load_parameters(repo)
    validation = export_inputs(P, repo, HERE)
    tables, log, solutions, budgets, summaries = {}, [], [], [], {}
    def case(name, parameters=P, *, alpha=.3, lam=10, beta=.1, mode='total', caps=None,
             switch_mode='share', detailed=False):
        r, X = solve(parameters, alpha, lam, beta, budget_mode=mode, caps=caps, switch_mode=switch_mode)
        row = dict(case=name, **flatten(r))
        log.append(dict(case=name, result=r))
        if X is not None:
            row['objective_common_lambda10_beta0.1'] = r['expected_error_count']+10*r['expected_api_usd']+.1*r['routing_share_L1_change']
        if detailed:
            summaries[name] = r
            if X is not None:
                B = build_caps(parameters, alpha, mode) if caps is None else caps
                solutions.extend(allocation_rows(parameters, X, name))
                budgets.extend(dict(case=name, **v) for v in budget_rows(parameters, X, B, mode))
        return row, X
    # All report experiments share these calibration coefficients and five caps.
    base, Xbase = case('m4_base', detailed=True)
    original = json.loads((repo / 'results/summary.json').read_text())
    if base['status'] != 'optimal' or abs(base['objective']-original['objective']) > 1e-7:
        raise AssertionError('The M4 base objective was not reproduced')
    validation['m4_objective_absolute_gap'] = abs(base['objective']-original['objective'])
    tables['budget_sweep'] = pd.DataFrame([case(f'alpha_{a:g}', alpha=float(a))[0]
        for a in sorted(set(np.round(np.linspace(0,.5,101),6)) | {.03,.033,.2,.25,.3,.35,.4,1.})])
    lambdas=[0,1,5,10,25,50,75,100,125,126,150,200,300,400,500,1000]
    tables['cost_sweep'] = pd.DataFrame([case(f'lambda_{l:g}',lam=l)[0] for l in lambdas])
    tables['joint_grid'] = pd.DataFrame([case(f'joint_{a:g}_{l:g}',alpha=a,lam=l)[0]
        for a in [.1,.15,.2,.25,.3,.35,.4,.5,1.] for l in [0,1,5,10,25,50,100,125,150,200,300,400,500,1000]])
    betas=[0,.005,.01,.02,.025,.03,.0325,.033,.03305,.0331,.035,.04,.05,.075,.1,.2,.5,1.]
    tables['switching_sweep'] = pd.DataFrame([case(f'beta_{b:g}',beta=b)[0] for b in betas])
    Bbase = build_caps(P)
    demand = []
    for growth in [0,.25,.5]:
        changed=dict(P, d=P['d'].copy())
        changed['d'][P['cats'].index('coding'),1] *= 1+growth
        for policy in ['frozen','scaled']:
            caps = Bbase if policy=='frozen' else build_caps(changed)
            row,_=case(f'demand_{policy}_{growth:g}',changed,caps=caps,detailed=True)
            row.update(coding_growth=growth,policy=policy)
            demand.append(row)
    tables['demand_what_if']=pd.DataFrame(demand)
    comparison=[base]
    for name,alpha,beta,mode,swmode in [
        ('equal_per_scenario',.3,.1,'equal_per_scenario','share'),
        ('single_cap_beta0.1',.3,.1,'single_cap','share'),
        ('single_cap_beta0',.3,0,'single_cap','share'),
        ('per_model_alpha0.3',.3,.1,'per_model','share'),
        ('m3_original',.7,.02,'per_model','volume')]:
        row,_=case(name,alpha=alpha,beta=beta,mode=mode,switch_mode=swmode,detailed=True)
        comparison.append(row)
    tables['budget_comparison']=pd.DataFrame(comparison)
    tables['allocation_comparison']=pd.DataFrame(solutions)
    tables['budget_utilization']=pd.DataFrame(budgets)
    tables['budget_schedule']=pd.DataFrame([
        dict(case=name,period=t+1,mean_cap_usd=float(B[t]@P['p']))
        for name,mode in [('m4_base','total'),('equal_per_scenario','equal_per_scenario'),('single_cap_beta0.1','single_cap')]
        for B in [build_caps(P,mode=mode)] for t in range(4)])
    # Check policy thresholds from unrounded optimization results.
    low, high=0.,.05
    for _ in range(28):
        middle=(low+high)/2
        r,_=case('feasibility_boundary',alpha=middle)
        if r['status']=='optimal': high=middle
        elif r['status']=='infeasible': low=middle
        else: raise RuntimeError('Unexpected status at feasibility boundary')
    no_cap,Xfree=case('budget_plateau_plan',alpha=1)
    plateau=float(np.max(budget_spend(P,Xfree)/build_caps(P,alpha=1)))
    temporary,_=case('beta0_threshold_plan',beta=0)
    beta_star=((base['expected_error_count']+10*base['expected_api_usd'])-
               (temporary['expected_error_count']+10*temporary['expected_api_usd']))/(
                temporary['switching_measure']-base['switching_measure'])
    below,_=case('below_switching_threshold',beta=beta_star-1e-5)
    above,_=case('above_switching_threshold',beta=beta_star+1e-5)
    if below['switching_measure']<60 or above['switching_measure']>1e-6:
        raise AssertionError('Switching-threshold policy check failed')
    thresholds=[dict(parameter='alpha_feasibility_lower_infeasible',value=low),
                dict(parameter='alpha_feasibility_upper_feasible',value=high),
                dict(parameter='alpha_spending_plateau',value=plateau),
                dict(parameter='beta_policy_change',value=beta_star)]
    qmean=np.einsum('kms,s->km',P['q'],P['p']);cmean=np.einsum('kms,s->km',P['c'],P['p'])
    for k,cat in enumerate(P['cats']):
        other=P['models'].index('mistralai/mixtral-8x7b-chat') if cat=='reasoning' else 0
        value=(qmean[k,P['ref']]-qmean[k,other])/(cmean[k,P['ref']]-cmean[k,other])
        thresholds.append(dict(parameter='lambda_quality_per_extra_dollar_'+cat,value=float(value)))
    tables['thresholds']=pd.DataFrame(thresholds)
    tables['report_checks']=report_checks(tables)
    for name,frame in tables.items(): frame.to_csv(out/(name+'.csv'),index=False)
    validation.update(report_checks_passed=int(tables['report_checks'].passed.sum()),
                      report_checks_total=len(tables['report_checks']),
                      optimal_solves=sum(x['result']['status']=='optimal' for x in log),
                      infeasible_solves=sum(x['result']['status']=='infeasible' for x in log),
                      threshold_bracket=[low,high],alpha_plateau=plateau,beta_threshold=beta_star,
                      switching_evaluated_from_actual_shares=True)
    write_json(out/'case_summaries.json',summaries)
    pd.DataFrame([dict(case=x['case'], **flatten(x['result']),
                       **x['result'].get('checks', {})) for x in log]).to_csv(out/'solve_checks.csv',index=False)
    write_json(out/'validation.json',validation)
    if not tables['report_checks'].passed.all():
        failed=tables['report_checks'].loc[~tables['report_checks'].passed]
        raise AssertionError('Report regression discrepancies:\n'+failed.to_string(index=False))
    if plots:
        from plot_results import plot_all
        plot_all(out,figures)
    files=['config.json','data/routerbench_selected.csv','data/provenance.json','router_model.py',
           'results/scenario_parameters.csv','results/split_manifest.csv','results/summary.json']
    metadata=dict(source_repository='https://github.com/GillianChen0323/IEOR4004-LLM-Routing',
        source_m4_commit=M4_COMMIT,report_project='https://www.overleaf.com/project/6af11fa6c2b88b3db00493a0',
        report_inspected='2026-12-06',python=platform.python_version(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','matplotlib']},
        source_sha256={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files},
        note='Reconstructed reproducible M5 implementation. Historical benchmark inputs; simulated demand; no live API calls. Original M4 files are retained.')
    write_json(out/'run_metadata.json',metadata)
    print(json.dumps(validation,indent=2))
    return validation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,default=HERE.parent)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--figures',type=Path,default=HERE/'figures')
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    run(args.repo_root,args.out,args.figures,not args.no_plots)
