"""Write the LaTeX table bodies used by the manuscript directly from the result CSVs.
Usage: python make_tables.py <results_dir> <out_dir>
The manuscript contains these tables inline; this script regenerates them for checking after a rerun."""
import sys, os, json
import pandas as pd, numpy as np
R, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(R, f))


def pct(x, d=1):
    if pd.isna(x):
        return '--'
    v = 100 * x
    if v >= 99.95 and v < 100:
        return '99.9'
    return f'{v:.{d}f}'


def w(name, s):
    open(os.path.join(O, name), 'w').write(s)
    print('wrote', name)


# --- SIF catalogue --------------------------------------------------------------------------------
s = json.load(open(os.path.join(R, 'T0_setup.json')))
d = json.load(open(os.path.join(os.path.dirname(R.rstrip('/')), 'data', 'te_ie_summary.json')))
rows = []
for sif in d['sifs']:
    tag = sif['tag']
    u = {'kPa': 'kPa', 'm3': 'm$^3$'}[sif['unit']]
    nie = sum(1 for ie in d['ies'] if ie['tag'].startswith('mv') and ie['chain'] and ie['chain'][0] == d['sifs'].index(sif))
    rows.append(f"{tag} & {sif['name'].replace(' (PAHH)', '').replace(' (LAHH)', '').replace(' (LALL)', '')} & {sif['trip']:g} {u} & {sif['limit']:g} {u} & {sif['sil']} & "
                f"{sif['pfd']:.0e}".replace('e-0', '$\\times10^{-') + "}$" + f" & {s['demand_rate_per_yr'][tag]:.2f} & {nie} \\\\")
w('tab_sif.tex', '\n'.join(rows) + '\n')

# --- initiating events ---------------------------------------------------------------------------
ie = rd('T_te_initiating_events.csv')
ie = ie[ie['ie'].astype(str).str.startswith('mv') & (ie['demand'] != 'none')]
rows = []
for _, r in ie.iterrows():
    resp = r['operator_response_min']
    rows.append(f"{r['name']} & {r['chain'].replace(' > ', ', ')} & {60 * float(r['t_demand_h']):.0f} & "
                f"{'yes' if r['reaches_hazard_limit'] else 'no'} & {'--' if pd.isna(resp) else f'{resp:.0f}'} \\\\")
w('tab_ie.tex', '\n'.join(rows) + '\n')

# --- detection -----------------------------------------------------------------------------------
t = rd('T2_detection.csv')
M = ['B1', 'BM', 'B2', 'BM+B2', 'B3', 'M1', 'B4']
names = {'S2': 'S2 bypass overrun', 'S9': 'S9 uncompensated bypass', 'S3': 'S3 overlapping bypasses', 'S4': 'S4 change hidden by bypass',
         'S5': 'S5 drift, no bypass', 'S6': 'S6 demand flooding', 'S7': 'S7 demand oscillation', 'A3': 'A3 change during feed outage',
         'A1': 'A1 change inside authorised window', 'A2': 'A2 in-memory implant'}
P = t.pivot(index='scenario', columns='method', values='rate')
N = t.groupby('scenario')['n'].first()
rows = []
for sc in ['S2', 'S9', 'S3', 'S4', 'S5', 'S6', 'S7', 'A3', 'A1', 'A2']:
    vals = [pct(P.loc[sc, m]) for m in M]
    best = max(P.loc[sc, m] for m in M)
    vals = [f'\\textbf{{{v}}}' if P.loc[sc, m] == best and best > 0.5 else v for v, m in zip(vals, M)]
    if sc == 'A1':
        rows.append('\\midrule')
    rows.append(f"{names[sc]} & {N[sc]} & " + ' & '.join(vals) + ' \\\\')
w('tab_detection.tex', '\n'.join(rows) + '\n')

# --- false alerts and ranking ---------------------------------------------------------------------
f = rd('T3_false_alerts.csv').set_index('method'); k = rd('T5_ranking.csv').set_index('method'); ab = rd('T9_ablation.csv').set_index('variant')
ep = pd.read_csv(os.path.join(R, 'raw_mc_seed1_episodes.csv.gz')); ep['labels'] = ep['labels'].fillna('')
pos = ep['labels'].str.contains('S2|S3|S4|S5|S6|S7|S9') & ~ep['labels'].str.contains('A')
lab = {'B1': 'B1 timer', 'BM': 'BM bypass management', 'B2': 'B2 checksum', 'BM+B2': 'BM+B2', 'B3': 'B3 linear RRS (patent)', 'M1': 'M1 additive coupling', 'B4': 'B4 proposed'}
rows = []
for m in M:
    rows.append(f"{lab[m]} & {pct(ep.loc[pos, m + '_det'].mean())} & {f.loc[m, 'false_alerts_per_sif_year']:.3f} ({f.loc[m, 'ci_lo']:.3f}--{f.loc[m, 'ci_hi']:.3f}) & "
                f"{k.loc[m, 'roc_auc']:.3f} & {k.loc[m, 'avg_precision']:.3f} & {k.loc[m, 'auc_S4_vs_undocumented']:.3f} \\\\")
w('tab_overall.tex', '\n'.join(rows) + '\n')

# --- ablation ----------------------------------------------------------------------------------------
an = {'B4': 'B4 (all elements)', 'B4-noCouple': 'without coupling floor', 'B4-noFloor': 'without integrity floor', 'B4-noOB': 'without overlap weight ($w_5=0$)',
      'B4-noChain': 'without protection-chain rule', 'M1': 'M1 (additive coupling only)', 'B3': 'B3 (patent formula)'}
rows = []
for v in ['B4', 'B4-noCouple', 'B4-noFloor', 'B4-noOB', 'B4-noChain', 'M1', 'B3']:
    r = ab.loc[v]
    rows.append(f"{an[v]} & {pct(r['det_S3'])} & {pct(r['det_S4'])} & {pct(r['det_S5'])} & {pct(r['det_S6'])} & {pct(r['det_S7'])} & {pct(r['S4_critical_share'])} & "
                f"{r['false_alerts_per_sif_year']:.3f} & {r['avg_precision']:.3f} \\\\")
    if v == 'B4':
        rows.append('\\midrule')
    if v == 'B4-noChain':
        rows.append('\\midrule')
w('tab_ablation.tex', '\n'.join(rows) + '\n')

# --- triage tiers ------------------------------------------------------------------------------------
tb = rd('T5b_tier_precision.csv')
tn = {'B2 checksum alarm (single tier)': 'B2 checksum alarm', 'B4 High or above (>=0.6)': 'B4 severity High or Critical', 'B4 Critical (>=0.8)': 'B4 severity Critical',
      'M1 alert (>=0.6)': 'M1 score $\\geq 0.6$', 'B3 alert (>=0.6)': 'B3 score $\\geq 0.6$'}
rows = []
for _, r in tb.iterrows():
    rows.append(f"{tn[r['tier']]} & {r['alerts_per_plant_year']:.2f} & {int(r['malicious'])} & {int(r['undocumented_benign'])} & {pct(r['precision'])} & {pct(r['recall_S4'])} & {pct(r['recall_S5'])} \\\\")
w('tab_triage.tex', '\n'.join(rows) + '\n')

# --- latent exposure -----------------------------------------------------------------------------------
lt = rd('T8_latent_exposure.csv')
rows = []
for sc in ['S4', 'S5', 'A3', 'A1', 'A2']:
    g = lt[lt.scenario == sc].set_index('method')
    cells = []
    for m in ['none (proof test only)', 'BM+B2', 'B3', 'B4']:
        cells.append(f"{g.loc[m, 'latent_median_h']:,.0f}".replace(',', '\\,'))
    cells.append(f"{g.loc['none (proof test only)', 'expected_unmitigated_events_per_incident']:.1e}".replace('e-0', '$\\times10^{-') + '}$')
    cells.append(f"{g.loc['B4', 'expected_unmitigated_events_per_incident']:.1e}".replace('e-0', '$\\times10^{-') + '}$')
    rows.append(f"{sc} & " + ' & '.join(cells) + ' \\\\')
w('tab_latent.tex', '\n'.join(rows) + '\n')

# --- soft PLC ------------------------------------------------------------------------------------------
sp = rd('T13_softplc_passivity.csv').set_index('condition'); kp = rd('T13b_softplc_run_pair_ks.csv')
rows = []
for c, nm, ki in (('baseline', 'No supervisor', 0), ('mirror (passive)', 'Mirror (passive)', 1), ('read-only poll 1 Hz', 'Read-only poll, 1 Hz', 2), ('read-only poll 20 Hz', 'Read-only poll, 20 Hz', 3)):
    r = sp.loc[c]
    if pd.isna(r['change_seen_latency_s']):
        lat = '--'
    elif c.startswith('mirror'):
        lat = '$\\leq$0.5 s$^{a}$'          # bounded by the HMI poll period; the measured value depends on poll phase
    else:
        lat = f"{1000 * r['change_seen_latency_s']:.0f} ms" if r['change_seen_latency_s'] < 0.1 else f"{r['change_seen_latency_s']:.2f} s"
    byts = f"{r['supervisor_bytes_to_plc_per_run']:,.0f}".replace(',', '\\,')
    rows.append(f"{nm} & {int(r['supervisor_tcp_sessions_to_plc'])} & {byts} & {int(r['write_requests'])} & {r['jitter_p50_us']:.0f} & {r['jitter_p99_us']:.0f} & "
                f"{kp.loc[ki, 'ks_D_median']:.2f} & {lat} \\\\")
w('tab_softplc.tex', '\n'.join(rows) + '\n')
