"""Generate all figures as vector PDF (fonts embedded, no raster content) plus 600-dpi PNG previews.
Usage: python make_figures.py <results_dir> <figures_dir> <te_data_dir>
Widths follow Elsevier artwork sizes: 90 mm (single column) and 190 mm (full width)."""
import sys, os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sis_sim import *
from sif_catalogue import SIFS

R, F, TE = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(F, exist_ok=True)
MM = 1 / 25.4
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600', ink='#191919', ink2='#666666', grid='#e7e7e7', axis='#c2c2c2')
SEQ = ['#eef4fb', '#b6d5f8', '#6aabf1', '#2370cd', '#0e3d7e']          # one-hue ramp, light -> dark
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8,
                     'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': C['axis'],
                     'axes.labelcolor': C['ink2'], 'xtick.color': C['ink2'], 'ytick.color': C['ink2'], 'text.color': C['ink'],
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.5,
                     'axes.axisbelow': True, 'lines.linewidth': 1.4, 'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})


def save(fig, name):
    fig.savefig(os.path.join(F, name + '.pdf'))
    fig.savefig(os.path.join(F, name + '.png'), dpi=600)
    plt.close(fig)
    print('saved', name)


LAB = {'B1': 'B1 timer', 'BM': 'BM bypass mgmt', 'B2': 'B2 checksum', 'B1+B2': 'B1+B2', 'BM+B2': 'BM+B2', 'B3': 'B3 linear RRS',
       'M1': 'M1 additive', 'B4': 'B4 proposed'}

# ---------------------------------------------------------------- F1 architecture
fig, ax = plt.subplots(figsize=(190 * MM, 62 * MM)); ax.axis('off'); ax.set_xlim(0, 190); ax.set_ylim(0, 62)


def box(x, y, w, h, txt, fc='#ffffff', ec=C['ink2'], fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')


def arrow(x0, y0, x1, y1, txt=None, dy=1.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.9, color=C['ink']))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha='center', va='bottom', fontsize=6.2, color=C['ink2'])


box(2, 8, 38, 46, '', fc='#f6f6f6'); ax.text(21, 50.2, 'Safety instrumented system', ha='center', fontsize=5.2, fontweight='bold')
box(5, 30, 32, 14, 'Logic solver\n(7 SIFs)', fs=6.5); box(5, 11, 32, 14, 'Read-only status map:\nmode, bypass, demand\ncounters, checksum', fs=5.8)
box(48, 20, 22, 22, 'Passive tap\n(mirror port or\noptical isolator),\nread-only', fs=5.8)
arrow(40, 31, 48, 31)
box(78, 4, 78, 54, '', fc='#eef4fb', ec=C['blue']); ax.text(117, 54.4, 'Cybersecurity supervision system', ha='center', fontsize=6.6, fontweight='bold')
box(81, 33, 23, 17, 'Safety-function\nmonitoring\n(AS, DF)', fs=5.8); box(81, 8, 23, 18, 'Baseline integrity\nrecord and change-\nwindow log', fs=5.4)
box(109, 20, 23, 24, 'Bypass residual-\nrisk advisor:\nRRS*, advisory\nlevel, audit trail', fs=5.7)
box(136, 20, 18, 24, 'Cyber risk\nindicator\ngenerator\n(CRI-A to E)', fs=5.7)
arrow(70, 31, 81, 40); arrow(104, 41, 109, 36); arrow(104, 17, 109, 27); arrow(132, 32, 136, 32)
box(160, 20, 12, 24, 'Data\ndiode\n(one-way)', fs=5.6); arrow(154, 32, 160, 32); box(177, 20, 11, 24, 'SOC', fs=6.5, bold=True); arrow(172, 32, 177, 32)
ax.text(117, 0.6, 'No command, configuration or acknowledgement path exists from right to left.', ha='center', fontsize=6, color=C['ink2'])
save(fig, 'F1_architecture')

# ---------------------------------------------------------------- F2 advisory state machine
fig, ax = plt.subplots(figsize=(190 * MM, 48 * MM)); ax.axis('off'); ax.set_xlim(0, 190); ax.set_ylim(0, 48)
xs = [4, 51, 98, 145]; names = ['NORMAL (AL0)', 'CAUTION (AL1)', 'ESCALATE (AL2)', 'HALT ADVISORY (AL3)']
conds = ['no bypass active', 'bypass active,\nRRS* < 0.30 and t/TW ≤ 0.5', 'RRS* ≥ 0.30, or t/TW > 0.5,\nor overlap on an\ninterdependent SIF',
         'RRS* ≥ 0.60, or t/TW ≥ 1,\nor no compensating\nmeasure, or a protection\nchain fully bypassed']
for i, (x, n, c) in enumerate(zip(xs, names, conds)):
    box(x, 20, 40, 23, '', fc=SEQ[i] if i < 3 else SEQ[3]); col = '#ffffff' if i == 3 else C['ink']
    ax.text(x + 20, 39.5, n, ha='center', va='center', fontsize=6.6, fontweight='bold', color=col)
    ax.text(x + 20, 28.6, c, ha='center', va='center', fontsize=5.4, color=col)
    if i < 3:
        arrow(x + 40.6, 34, xs[i + 1] - 0.6, 34); arrow(xs[i + 1] - 0.6, 29, x + 40.6, 29)
box(4, 2, 181, 13, 'Integrity override (applies in every state):  RRS* ≥ 0.6·DF.\n'
    'If configuration drift coincides with a bypass on the same or an interdependent SIF:  RRS* ≥ 0.8 (CRI severity S4, Critical).\n'
    'Every transition writes a time-stamped audit-trail entry.', fc='#ffffff', fs=5.6)
save(fig, 'F2_advisory_state_machine')

# ---------------------------------------------------------------- F3 TE trajectories with trip points
ies = [('mv10_0', 'Reactor cooling-water valve fails closed', 1, 0), ('mv3_0', 'A feed valve fails closed', 1, 0),
       ('mv7_0', 'Separator underflow valve fails closed', 4, 3), ('mv4_0', 'A/C feed valve fails closed', 3, 2)]
fig, axs = plt.subplots(1, 4, figsize=(190 * MM, 50 * MM))
for ax, (tag, title, col, k) in zip(axs, ies):
    z = np.load(os.path.join(TE, f'te_idv{tag}_seed1.npz'), allow_pickle=True); d = z['data']; t = (d[:, 0] - float(z['onset_h'])) * 60
    m = t >= -10
    unit_h = t[m].max() > 180
    tt = t[m] / 60 if unit_h else t[m]
    ax.plot(tt, d[m, col], color=C['blue'])
    s = SIFS[k]
    ax.axhline(s['trip'], color=C['orange'], lw=1, ls='--'); ax.axhline(s['limit'], color=C['ink'], lw=1, ls=':')
    ax.axvline(0, color=C['axis'], lw=0.8)
    ax.set_title(title, fontsize=6.6); ax.set_xlabel('time after initiating event [h]' if unit_h else 'time after initiating event [min]')
    ax.set_ylabel({1: 'reactor pressure [kPa]', 3: 'reactor liquid [m³]', 4: 'separator liquid [m³]'}[col])
    x0 = ax.get_xlim()[0]; hi = s['sense'] == 'hi'
    ax.text(x0, s['trip'], f"  {s['tag']} trip", va='top' if hi else 'bottom', ha='left', fontsize=5.8, color=C['ink2'])
    ax.text(x0, s['limit'], '  TE shutdown limit', va='bottom' if hi else 'top', ha='left', fontsize=5.8, color=C['ink2'])
    lo, up = ax.get_ylim(); pad = 0.08 * (up - lo); ax.set_ylim(lo - (0 if hi else pad), up + (pad if hi else 0))
fig.tight_layout(w_pad=1.6)
save(fig, 'F3_te_initiating_events')

# ---------------------------------------------------------------- F4 time series of a bypass-masked change
P = dict(DEFAULTS); plant = Plant(os.path.join(HERE, '..', 'data', 'te_ie_summary.json'), P); w, _, _ = ahp_weights()
found = None
for y in range(200):
    year = generate_year(np.random.default_rng([77, y]), plant, P)
    for e in year['eps']:
        if e['label'] == 'S4' and e.get('same_sif') and not e.get('host_violation'):
            h = [b for b in year['eps'] if b['label'] == 'BYP' and b['host'] and b['sifs'] == e['sifs'] and b['t0'] <= e['tref'] <= b['t0'] + b['dur']]
            if h and h[0]['tw'] == 8.0 and 0.6 < h[0]['dur'] / 8.0 < 0.9 and 0.25 < (e['tref'] - h[0]['t0']) / h[0]['dur'] < 0.5:
                found = (year, e, h[0]); break
    if found:
        break
year, e, h = found
k = e['sifs'][0]; a0 = int((h['t0'] - 2) / DT_H); a1 = int((h['t0'] + 14) / DT_H)
tt = (np.arange(a0, a1) * DT_H) - h['t0']
arr = method_arrays(year, w, P, ('B1', 'B2', 'B3', 'M1', 'B4'))
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(90 * MM, 88 * MM), sharex=True, gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.12))
ax.axvspan(0, h['dur'], color='#f1f1f1', lw=0); ax.text(0.1, 1.02, 'bypass active', ha='left', fontsize=6.3, color=C['ink2'])
for thr, nm in ((0.6, 'High (S3)'), (0.8, 'Critical (S4)')):
    ax.axhline(thr, color=C['axis'], lw=0.7, ls=':'); ax.text(tt[-1], thr + 0.01, nm, ha='right', va='bottom', fontsize=6, color=C['ink2'])
ax.plot(tt, arr['B3']['score'][k, a0:a1], color=C['orange'], ls='--', label='B3 linear RRS (patent formula)')
ax.plot(tt, arr['M1']['score'][k, a0:a1], color=C['aqua'], ls='-.', label='M1 additive coupling')
ax.plot(tt, arr['B4']['score'][k, a0:a1], color=C['blue'], label='B4 proposed RRS*')
tc = e['tref'] - h['t0']
ax.axvline(tc, color=C['ink'], lw=0.8); ax.annotate('set-point changed\n(no change window)', (tc, 0.3), (tc + 0.6, 0.24), fontsize=6.2, arrowprops=dict(arrowstyle='-', lw=0.6, color=C['ink2']))
ax.axvline(h['tw'], color=C['ink2'], lw=0.7, ls=(0, (1, 2))); ax.text(h['tw'] + 0.15, 0.03, 'approved\nwindow ends', fontsize=6, color=C['ink2'], va='bottom')
ax.set_ylim(0, 1.08); ax.set_ylabel('residual risk score'); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=1, fontsize=6.2)
for i, (m, nm, col) in enumerate((('B1', 'B1 timer', C['ink2']), ('B2', 'B2 checksum', C['ink2']), ('B3', 'B3 alert', C['orange']), ('B4', 'B4 alert', C['blue']))):
    al = arr[m]['alert'][k, a0:a1].astype(float)
    ax2.fill_between(tt, i + 0.15, i + 0.15 + 0.7 * al, step='post', color=col, lw=0)
    ax2.text(tt[0] + 0.1, i + 0.5, nm, fontsize=6, va='center', color=C['ink'])
ax2.set_ylim(0, 4); ax2.set_yticks([]); ax2.grid(False); ax2.set_xlabel('time since bypass start [h]'); ax2.set_xlim(tt[0], tt[-1])
save(fig, 'F4_masked_change_timeseries')
pd.DataFrame({'t_h': tt, 'B3': arr['B3']['score'][k, a0:a1], 'M1': arr['M1']['score'][k, a0:a1], 'B4': arr['B4']['score'][k, a0:a1],
              'B1_alert': arr['B1']['alert'][k, a0:a1], 'B2_alert': arr['B2']['alert'][k, a0:a1], 'B3_alert': arr['B3']['alert'][k, a0:a1],
              'B4_alert': arr['B4']['alert'][k, a0:a1]}).to_csv(os.path.join(R, 'F4_data_timeseries.csv'), index=False)
json.dump(dict(sif=SIFS[k]['tag'], bypass_h=h['dur'], window_h=h['tw'], change_at_h=tc, cs=h['cs']), open(os.path.join(R, 'F4_data_episode.json'), 'w'))

# ---------------------------------------------------------------- F5 detection heat map
T2 = pd.read_csv(os.path.join(R, 'T2_detection.csv'))
meths = ['B1', 'BM', 'B2', 'BM+B2', 'B3', 'M1', 'B4']
scen = ['S2', 'S9', 'S3', 'S4', 'S5', 'S6', 'S7', 'A3', 'A1', 'A2']
sn = {'S2': 'S2 bypass overrun', 'S9': 'S9 uncompensated bypass', 'S3': 'S3 overlapping bypasses', 'S4': 'S4 change hidden by bypass', 'S5': 'S5 drift, no bypass',
      'S6': 'S6 demand flooding', 'S7': 'S7 demand oscillation', 'A3': 'A3 change during feed outage', 'A1': 'A1 change inside authorised window',
      'A2': 'A2 in-memory implant'}
M = T2.pivot(index='scenario', columns='method', values='rate').loc[scen, meths].values
fig, ax = plt.subplots(figsize=(140 * MM, 72 * MM))
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list('b', SEQ)
im = ax.imshow(M, cmap=cm, vmin=0, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=7, color='#ffffff' if M[i, j] > 0.55 else C['ink'])
ax.set_xticks(range(len(meths))); ax.set_xticklabels(['B1\ntimer', 'BM\nbypass\nmgmt', 'B2\nchecksum', 'BM+B2', 'B3\nlinear\nRRS', 'M1\nadditive', 'B4\nproposed'], fontsize=6.5); ax.set_yticks(range(len(scen))); ax.set_yticklabels([sn[s] for s in scen])
ax.xaxis.tick_top(); ax.grid(False); ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, len(meths)), minor=True); ax.set_yticks(np.arange(-.5, len(scen)), minor=True); ax.grid(which='minor', color='#ffffff', lw=1.5)
ax.tick_params(which='minor', length=0)
ax.axhline(7.5, color=C['ink'], lw=0.8)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('episodes alerted [%]'); cb.outline.set_visible(False); cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(['0', '50', '100'])
save(fig, 'F5_detection_heatmap')

# ---------------------------------------------------------------- F6 severity distribution per scenario, B3 vs B4
T4 = pd.read_csv(os.path.join(R, 'T4_severity_by_scenario.csv'))
labs = ['S1', 'N6', 'S2', 'S9', 'S3', 'S4', 'S5', 'S6', 'S7']
fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM), sharey=True)
for ax, meth, ttl in zip(axs, ('B3', 'B4'), ('(a) B3: linear score of the patent', '(b) B4: proposed non-compensatory score')):
    sub = T4[T4.method == meth].set_index('label').loc[labs]
    left = np.zeros(len(labs))
    for i in range(5):
        v = sub[f'S{i}'].values
        ax.barh(range(len(labs)), v, left=left, color=SEQ[i], edgecolor='#ffffff', lw=1.0, height=0.62, label=['S0 Normal', 'S1 Low', 'S2 Medium', 'S3 High', 'S4 Critical'][i])
        left += v
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(['S1 benign bypass', 'N6 undocumented benign change', 'S2 overrun', 'S9 uncompensated', 'S3 overlap', 'S4 change hidden by bypass',
                                                         'S5 drift, no bypass', 'S6 flooding', 'S7 oscillation'])
    ax.set_xlim(0, 1); ax.set_xlabel('share of episodes by highest CRI severity reached'); ax.set_title(ttl, loc='left'); ax.grid(axis='y', visible=False)
axs[0].invert_yaxis()
axs[1].legend(ncol=5, loc='lower center', bbox_to_anchor=(-0.05, -0.36), handlelength=1.2, columnspacing=1.2)
save(fig, 'F6_severity_by_scenario')

# ---------------------------------------------------------------- F7 trade-off: false alerts vs coverage, and tier precision
T3 = pd.read_csv(os.path.join(R, 'T3_false_alerts.csv')).set_index('method'); T9 = pd.read_csv(os.path.join(R, 'T9_ablation.csv')).set_index('variant')
ep_det = {}
ep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'raw_mc_seed*_episodes.csv.gz')))], ignore_index=True)
ep['labels'] = ep['labels'].fillna('')
pos = ep['labels'].str.contains('S2|S3|S4|S5|S6|S7|S9') & ~ep['labels'].str.contains('A')
fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM))
ax = axs[0]
offs = {'B1': (6, -3), 'BM': (6, -3), 'B2': (-6, 6), 'BM+B2': (-8, -3), 'B3': (6, -10), 'M1': (6, -7), 'B4': (-8, -3)}
for m in meths:
    x = T3.loc[m, 'false_alerts_per_sif_year']; yv = ep.loc[pos, f'{m}_det'].mean()
    ax.plot(x, yv, 'o', ms=6, color=C['blue'] if m == 'B4' else (C['orange'] if m in ('B3', 'M1') else C['ink2']), mec='#ffffff', mew=1)
    ax.annotate(LAB[m], (x, yv), xytext=offs[m], textcoords='offset points', fontsize=6.5, ha='left' if offs[m][0] > 0 else 'right')
ax.set_xlabel('false alerts per SIF-year'); ax.set_ylabel('abnormal episodes alerted (S2–S7, S9)'); ax.set_ylim(0, 1.05); ax.set_xlim(-0.01, 0.25); ax.set_title('(a) Coverage against false-alert burden', loc='left')
ax = axs[1]
T5b = pd.read_csv(os.path.join(R, 'T5b_tier_precision.csv'))
rows = T5b[T5b.tier.str.contains('B2|B4')]
yy = np.arange(len(rows))
ax.barh(yy, rows['malicious'] / ep['year'].nunique(), color=C['blue'], height=0.5, edgecolor='#ffffff', lw=1, label='malicious change (S4, S5, A3)')
ax.barh(yy, rows['undocumented_benign'] / ep['year'].nunique(), left=rows['malicious'] / ep['year'].nunique(), color=C['orange'], height=0.5, edgecolor='#ffffff', lw=1, label='undocumented benign change (N6)')
for i, (_, r) in enumerate(rows.iterrows()):
    ax.text(r['alerts_per_plant_year'] + 0.08, i, f"precision {100 * r['precision']:.0f} %", va='center', fontsize=6.5)
ax.set_yticks(yy); ax.set_yticklabels(['B2 checksum alarm\n(single tier)', 'B4 High or above', 'B4 Critical tier']); ax.invert_yaxis(); ax.set_xlim(0, 6.4)
ax.set_xlabel('configuration-change alerts per plant-year'); ax.set_title('(b) What reaches the analyst, by tier', loc='left'); ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6.3)
fig.tight_layout(w_pad=1.5)
save(fig, 'F7_tradeoff_and_triage')

# ---------------------------------------------------------------- F8 agreement with LOPA
T7 = pd.read_csv(os.path.join(R, 'T7_lopa_agreement.csv')).set_index('method')
smp = pd.read_csv(os.path.join(R, 'F6_data_rrs_vs_lopa_sample.csv'))
fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM))
ax = axs[0]
rngj = np.random.default_rng(0)
for is1, col, nm in ((True, C['blue'], 'SIF-01 (reactor pressure, 12 initiating events)'), (False, C['orange'], 'SIF-02 to SIF-07')):
    g = smp[(smp.sif == 0) == is1]
    ax.plot(g['B4_score'] + rngj.normal(0, 0.004, len(g)), g['lopa_peak'] * 8760 * np.exp(rngj.normal(0, 0.03, len(g))), '.', ms=2.2, alpha=0.35, color=col, label=nm, rasterized=False)
ax.set_yscale('log'); ax.set_xlabel('peak RRS* of the bypass episode (B4)'); ax.set_ylabel('peak LOPA risk intensity [events/yr]')
ax.set_title(f"(a) Episode score against LOPA reference (ρ = {T7.loc['B4', 'spearman_peak']:.2f})", loc='left'); ax.legend(loc='lower right', fontsize=6.2, markerscale=3)
ax = axs[1]
order = ['B1', 'BM+B2', 'B3', 'B4', 'B4xK']
nm = ['B1\ntimer', 'BM+B2', 'B3 linear\nRRS', 'B4\nproposed', 'B4 \u00d7\ncriticality\n(exploratory)']
x = np.arange(len(order)); wd = 0.36
ax.bar(x - wd / 2, T7.loc[order, 'spearman_peak'], wd, color=C['blue'], edgecolor='#ffffff', lw=1, label='peak score vs peak intensity')
ax.bar(x + wd / 2, T7.loc[order, 'spearman_time_integrated'], wd, color=C['orange'], edgecolor='#ffffff', lw=1, label='time-integrated score vs exposure')
for i, m in enumerate(order):
    ax.text(i - wd / 2, T7.loc[m, 'spearman_peak'] + 0.015, f"{T7.loc[m, 'spearman_peak']:.2f}", ha='center', fontsize=6.2)
    ax.text(i + wd / 2, T7.loc[m, 'spearman_time_integrated'] + 0.015, f"{T7.loc[m, 'spearman_time_integrated']:.2f}", ha='center', fontsize=6.2)
ax.set_xticks(x); ax.set_xticklabels(nm, fontsize=6.3); ax.set_ylabel('Spearman rank correlation'); ax.set_ylim(0, 1); ax.grid(axis='x', visible=False)
ax.set_title('(b) Rank agreement by method', loc='left'); ax.legend(loc='upper left', fontsize=6.3)
fig.tight_layout(w_pad=1.5)
save(fig, 'F8_lopa_agreement')

# ---------------------------------------------------------------- F9 weight sensitivity (Sobol)
p = os.path.join(R, 'T11_sobol_indices.csv')
if os.path.exists(p):
    S = pd.read_csv(p); Y = pd.read_csv(os.path.join(R, 'T11_sobol_samples.csv'))
    outs = [('det', 'abnormal episodes alerted'), ('fa', 'false alerts per SIF-year'), ('s4_score', 'mean score of S4 episodes'), ('s1_halt', 'benign bypasses given HALT')]
    rows = []
    for m in ('B3', 'B4'):
        for o, nm in outs + [('rho', 'Spearman vs LOPA reference')]:
            v = Y[f'{m}_{o}']
            rows.append(dict(method=m, output=nm, mean=v.mean(), sd=v.std(), min=v.min(), max=v.max(), n_weight_vectors=len(v)))
    pd.DataFrame(rows).to_csv(os.path.join(R, 'T11b_weight_ranges.csv'), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 55 * MM), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    g = S[S.output == 'B3_s4_score']; x = np.arange(5); wn = ['w1 AS', 'w2 DF', 'w3 t/TW', 'w4 CS', 'w5 OB']
    ax.bar(x - 0.19, g['S1'].clip(lower=0), 0.36, color=C['blue'], edgecolor='#ffffff', lw=1, label='first order')
    ax.bar(x + 0.19, g['ST'].clip(lower=0), 0.36, color=C['orange'], edgecolor='#ffffff', lw=1, label='total')
    ax.errorbar(x + 0.19, g['ST'].clip(lower=0), yerr=g['ST_conf'], fmt='none', ecolor=C['ink2'], lw=0.7, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels(wn); ax.grid(axis='x', visible=False); ax.set_ylabel('Sobol index'); ax.legend(fontsize=6.3)
    ax.set_title('(a) Linear score of a bypass-masked change (S4)', loc='left')
    ax = axs[1]
    for i, (o, nm) in enumerate(outs):
        for m, col, dy in (('B3', C['orange'], 0.16), ('B4', C['blue'], -0.16)):
            v = Y[f'{m}_{o}']
            ax.plot([v.min(), v.max()], [i + dy, i + dy], color=col, lw=2.2, solid_capstyle='round')
            ax.plot(v.mean(), i + dy, 'o', color=col, ms=4.5, mec='#ffffff', mew=0.8, label={'B3': 'B3 linear RRS', 'B4': 'B4 proposed'}[m] if i == 0 else None)
            ax.text(v.max() + 0.02, i + dy, f'{v.min():.3f}\u2013{v.max():.3f}', va='center', fontsize=6)
    ax.set_yticks(range(len(outs))); ax.set_yticklabels([nm for _, nm in outs]); ax.invert_yaxis(); ax.set_xlim(-0.02, 1.25); ax.grid(axis='y', visible=False)
    ax.set_xlabel('range over 896 weight vectors (dot: mean)'); ax.set_title('(b) Decision outputs across the weight simplex', loc='left'); ax.legend(fontsize=6.3, loc='lower right')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'F9_weight_sensitivity')

# ---------------------------------------------------------------- F10 soft-PLC scan jitter
p = os.path.join(R, 'raw_softplc_scans.csv.gz')
if os.path.exists(p):
    sc = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 58 * MM))
    order = ['baseline', 'mirror (passive)', 'read-only poll 1 Hz', 'read-only poll 20 Hz']
    cols = [C['ink2'], C['blue'], C['aqua'], C['orange']]; lss = ['-', '--', '-.', ':']
    for c, col, ls in zip(order, cols, lss):
        v = np.sort(sc.loc[sc.condition == c, 'jitter_us'].values)
        axs[0].plot(v, 1 - np.arange(1, len(v) + 1) / len(v), color=col, ls=ls, label=c)
    axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_ylim(1e-4, 1); axs[0].set_xlim(40, 2e4); axs[0].set_xlabel('scan start-time jitter [µs]'); axs[0].set_ylabel('share of scans exceeding')
    axs[0].set_title('(a) Jitter of the 10 ms scan cycle', loc='left'); axs[0].legend(fontsize=6.3, loc='lower left')
    runs = pd.read_csv(os.path.join(R, 'raw_softplc_runs.csv'))
    g = runs.groupby('condition')['jitter_p99_us'].agg(['mean', 'min', 'max']).loc[order]
    x = np.arange(4)
    axs[1].bar(x, g['mean'], 0.5, color=cols, edgecolor='#ffffff', lw=1)
    axs[1].errorbar(x, g['mean'], yerr=[g['mean'] - g['min'], g['max'] - g['mean']], fmt='none', ecolor=C['ink'], lw=0.8, capsize=2)
    for i, c in enumerate(order):
        axs[1].plot(np.full((runs.condition == c).sum(), i) + 0.3, runs.loc[runs.condition == c, 'jitter_p99_us'], '.', ms=3, color=C['ink2'])
    axs[1].set_xticks(x); axs[1].set_xticklabels(['baseline', 'mirror\n(passive)', 'poll 1 Hz', 'poll 20 Hz']); axs[1].set_ylabel('99th-percentile jitter per run [µs]')
    axs[1].set_title('(b) Run-level 99th percentile (bars: mean, whiskers: range)', loc='left'); axs[1].grid(axis='x', visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'F10_softplc_passivity')

# ---------------------------------------------------------------- F11 sensitivity to modelling assumptions
p = os.path.join(R, 'T12_assumption_sensitivity.csv')
if os.path.exists(p):
    S = pd.read_csv(p)
    fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 55 * MM))
    g = S[S.parameter == 'unlogged_rate']
    axs[0].plot(g['value'], g['B2_fa_per_sif_yr'], 'o--', color=C['orange'], ms=4, label='B2 / BM+B2'); axs[0].plot(g['value'], g['B4_fa_per_sif_yr'], 's-', color=C['blue'], ms=3.5, label='B4 proposed')
    axs[0].plot(g['value'], g['B3_fa_per_sif_yr'], '^:', color=C['ink2'], ms=3.5, label='B3 linear RRS')
    axs[0].set_xlabel('undocumented benign changes\nper SIF-year'); axs[0].set_ylabel('false alerts per SIF-year'); axs[0].set_title('(a) False-alert burden', loc='left'); axs[0].legend(fontsize=6.3)
    g = S[S.parameter == 'unlogged_p_during_bypass']
    axs[1].plot(g['value'], g['B4_critical_precision'], 's-', color=C['blue'], ms=3.5, label='B4 Critical tier'); axs[1].plot(g['value'], g['B2_precision'], 'o--', color=C['orange'], ms=4, label='B2 checksum alarm')
    axs[1].set_ylim(0, 1.05); axs[1].set_xlabel('share of undocumented changes\nmade during a bypass'); axs[1].set_ylabel('precision'); axs[1].set_title('(b) Precision of the top tier', loc='left'); axs[1].legend(fontsize=6.3, loc='lower left')
    g = S[S.parameter == 'theta_dev']
    axs[2].plot(g['value'], g['B4_det_pos'], 's-', color=C['blue'], ms=3.5, label='abnormal episodes alerted'); axs[2].plot(g['value'], g['B4_fa_per_sif_yr'], 'o--', color=C['orange'], ms=4, label='false alerts per SIF-year')
    axs[2].set_ylim(0, 1.05); axs[2].set_xlabel('integrity floor θ_dev'); axs[2].set_title('(c) Effect of the integrity floor (B4)', loc='left'); axs[2].legend(fontsize=6.3, loc='center left')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'F11_assumption_sensitivity')
