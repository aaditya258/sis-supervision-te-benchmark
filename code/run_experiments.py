"""Monte Carlo experiments. Usage:
  python run_experiments.py main   <n_years> <seed0> <out_prefix>
  python run_experiments.py sens   <n_years> <seed0> <out_csv>
  python run_experiments.py sobol  <n_years> <N> <seed0> <out_prefix>
"""
import sys, os, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sis_sim import *
SUMMARY = os.path.join(HERE, '..', 'data', 'te_ie_summary.json')


def run_main(n_years, seed0, prefix, P=None, methods=METHODS):
    P = dict(DEFAULTS) if P is None else P
    plant = Plant(SUMMARY, P)
    w, _, _ = ahp_weights()
    all_recs, fa_rows = [], []
    for y in range(n_years):
        rng = np.random.default_rng([seed0, y])
        year = generate_year(rng, plant, P)
        recs, fa = evaluate_year(year, w, P, methods, yid=seed0 * 100000 + y)
        all_recs.extend(recs)
        for m, d in fa.items():
            row = dict(year=seed0 * 100000 + y, method=m)
            for k, v in d.items():
                if isinstance(v, list):
                    for i, x in enumerate(v):
                        row[f'{k}_{i}'] = x
                else:
                    row[k] = v
            fa_rows.append(row)
    ep = pd.DataFrame(all_recs); fa = pd.DataFrame(fa_rows)
    if prefix:
        ep.to_csv(prefix + '_episodes.csv.gz', index=False)
        fa.to_csv(prefix + '_false_alerts.csv', index=False)
    return ep, fa


def summarise(ep, fa, n_sif):
    """Compact summary used by the sensitivity sweeps."""
    out = {}
    lab = ep['labels'].fillna('')
    pos = lab.str.contains('S2|S3|S4|S5|S6|S7|S9') & ~lab.str.contains('A')
    for m in ('B1', 'B2', 'BM+B2', 'B3', 'B4'):
        out[f'{m}_det_pos'] = float(ep.loc[pos, f'{m}_det'].mean())
        out[f'{m}_fa_per_sif_yr'] = float(fa.loc[fa.method == m, 'total'].mean() / n_sif)
    s4 = lab == 'S4'; n6 = lab == 'N6'
    crit_tp = int((ep.loc[s4, 'B4_score'] >= 0.8).sum()); crit_fp = int((ep.loc[n6, 'B4_score'] >= 0.8).sum())
    out['B4_critical_precision'] = crit_tp / max(1, crit_tp + crit_fp)
    out['B4_critical_recall_S4'] = float((ep.loc[s4, 'B4_score'] >= 0.8).mean())
    hi_tp = int(ep.loc[lab.isin(['S4', 'S5']), 'B2_det'].sum()); hi_fp = int(ep.loc[n6, 'B2_det'].sum())
    out['B2_precision'] = hi_tp / max(1, hi_tp + hi_fp)
    return out


def run_sens(n_years, seed0, out_csv):
    rows = []
    grid = [('unlogged_rate', [0.0, 0.1, 0.2, 0.5, 1.0]), ('unlogged_p_during_bypass', [0.0, 0.25, 0.5, 1.0]),
            ('bypass_rate', [1.0, 2.0, 4.0, 8.0, 12.0]), ('dur_sigma', [0.25, 0.45, 0.65]),
            ('theta_dev', [0.4, 0.5, 0.6, 0.7]), ('theta_couple', [0.7, 0.8, 0.9]), ('flood_full_count', [5, 10, 20])]
    for name, vals in grid:
        for v in vals:
            P = dict(DEFAULTS); P[name] = v
            ep, fa = run_main(n_years, seed0, None, P, methods=('B1', 'B2', 'BM+B2', 'B3', 'B4'))
            r = dict(parameter=name, value=v); r.update(summarise(ep, fa, 7)); rows.append(r)
            print(r, flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def run_sobol(n_years, N, seed0, prefix):
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
    from scipy.stats import spearmanr
    P = dict(DEFAULTS); plant = Plant(SUMMARY, P)
    years = [generate_year(np.random.default_rng([seed0, y]), plant, P) for y in range(n_years)]
    for yr in years:                                   # keep only what the score needs
        for k in ('risk', 'compromised', 'byp_true', 'n1h'):
            if k != 'risk':
                yr.pop(k, None)
    names = ['w1_AS', 'w2_DF', 'w3_T', 'w4_CS', 'w5_OB']
    problem = dict(num_vars=5, names=names, bounds=[[0.05, 1.0]] * 5)
    Xs = sobol_sample.sample(problem, N, calc_second_order=False, seed=seed0)
    outs = []
    t0 = time.time()
    for i, raw in enumerate(Xs):
        w = raw / raw.sum()
        recs_all, fa_tot = [], {m: 0 for m in ('B3', 'B4')}
        for yid, yr in enumerate(years):
            recs, fa = evaluate_year(yr, w, P, ('B3', 'B4'), yid=yid)
            recs_all.extend(recs)
            for m in fa_tot:
                fa_tot[m] += fa[m]['total']
        ep = pd.DataFrame(recs_all); lab = ep['labels'].fillna('')
        pos = lab.str.contains('S2|S3|S4|S5|S6|S7|S9') & ~lab.str.contains('A')
        byp = lab.str.contains('S1|S2|S3|S9|N3') | (lab == 'S4')
        row = {}
        for m in ('B3', 'B4'):
            row[f'{m}_det'] = ep.loc[pos, f'{m}_det'].mean()
            row[f'{m}_fa'] = fa_tot[m] / (n_years * plant.ns)
            row[f'{m}_rho'] = spearmanr(ep.loc[byp, f'{m}_score'], ep.loc[byp, 'lopa_peak']).correlation
            row[f'{m}_s4_score'] = ep.loc[lab == 'S4', f'{m}_score'].mean()
            row[f'{m}_s1_halt'] = (ep.loc[lab == 'S1', f'{m}_almax'] >= 3).mean()
        outs.append(row)
        if i % 100 == 0:
            print(i, len(Xs), round(time.time() - t0), flush=True)
    Y = pd.DataFrame(outs)
    pd.concat([pd.DataFrame(Xs / Xs.sum(1, keepdims=True), columns=names), Y], axis=1).to_csv(prefix + '_samples.csv', index=False)
    rows = []
    for col in Y.columns:
        y = Y[col].values.astype(float)
        if np.nanstd(y) < 1e-12:
            for n in names:
                rows.append(dict(output=col, weight=n, S1=0.0, S1_conf=0.0, ST=0.0, ST_conf=0.0, out_mean=float(np.nanmean(y)), out_sd=0.0))
            continue
        Si = sobol_analyze.analyze(problem, y, calc_second_order=False, seed=seed0)
        for j, n in enumerate(names):
            rows.append(dict(output=col, weight=n, S1=Si['S1'][j], S1_conf=Si['S1_conf'][j], ST=Si['ST'][j], ST_conf=Si['ST_conf'][j],
                             out_mean=float(y.mean()), out_sd=float(y.std())))
    pd.DataFrame(rows).to_csv(prefix + '_indices.csv', index=False)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'main':
        ep, fa = run_main(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]); print('episodes', len(ep))
    elif mode == 'sens':
        run_sens(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif mode == 'sobol':
        run_sobol(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
