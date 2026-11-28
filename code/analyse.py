"""Turn the raw Monte Carlo output into the result tables (CSV). Usage: python analyse.py <results_dir>"""
import sys, os, glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score, average_precision_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sis_sim import DEFAULTS, Plant, ahp_weights, AHP_MATRIX, SCENARIOS, METHODS

R = sys.argv[1]
P = dict(DEFAULTS)
plant = Plant(os.path.join(HERE, '..', 'data', 'te_ie_summary.json'), P)
ep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'raw_mc_seed*_episodes.csv.gz')))], ignore_index=True)
fa = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'raw_mc_seed*_false_alerts.csv')))], ignore_index=True)
ep['labels'] = ep['labels'].fillna('')
n_years = ep['year'].nunique(); NS = plant.ns
MAIN = ['B1', 'BM', 'B2', 'B1+B2', 'BM+B2', 'B3', 'M1', 'B4']
ABL = ['B4', 'B4-noCouple', 'B4-noFloor', 'B4-noOB', 'B4-noChain', 'M1', 'B3']
rng = np.random.default_rng(0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def has(l):
    return ep['labels'].str.split('|').apply(lambda x: l in x)


# ---- T0: set-up summary -------------------------------------------------------------------------
w, lmax, cr = ahp_weights()
setup = dict(n_plant_years=int(n_years), n_sif=NS, n_episodes=int(len(ep)), ahp_weights=dict(zip(['w1_AS', 'w2_DF', 'w3_T', 'w4_CS', 'w5_OB'], [round(float(x), 4) for x in w])),
             ahp_lambda_max=round(lmax, 4), ahp_consistency_ratio=round(cr, 4), ahp_matrix=AHP_MATRIX.round(4).tolist(),
             demand_rate_per_yr={s['tag']: float(r) for s, r in zip(plant.sifs, plant.demand_rate)},
             hazard_rate_if_failed_per_yr={s['tag']: float(r) for s, r in zip(plant.sifs, plant.hazard_rate)},
             interdependent_pairs=[[plant.sifs[a]['tag'], plant.sifs[b]['tag']] for a in range(NS) for b in range(a + 1, NS) if plant.inter[a, b]],
             parameters={k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()})
json.dump(setup, open(os.path.join(R, 'T0_setup.json'), 'w'), indent=1)

# ---- T1: episode counts ---------------------------------------------------------------------------
rows = []
for l, d in SCENARIOS.items():
    m = has(l)
    rows.append(dict(label=l, description=d, n_episodes=int(m.sum()), per_plant_year=round(m.sum() / n_years, 3)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T1_episode_counts.csv'), index=False)

# ---- T2: detection rate and time to alert -------------------------------------------------------
rows = []
scen = ['S2', 'S3', 'S4', 'S4-same', 'S4-inter', 'S5', 'S6', 'S7', 'S9', 'A1', 'A2', 'A3']
for l in scen:
    if l == 'S4-same':
        m = has('S4') & (ep['same_sif'] == True)
    elif l == 'S4-inter':
        m = has('S4') & (ep['same_sif'] == False)
    else:
        m = has(l)
    sub = ep[m]
    # reference instant of the abnormal condition: overlap start (S3), bypass start (S9), else the stored one
    shift = (sub['tref'] - sub['ov_t']) if l == 'S3' else (sub['tw'] if l == 'S9' else 0.0)
    for meth in METHODS:
        k = int(sub[f'{meth}_det'].sum()); n = len(sub)
        lo, hi = wilson(k, n)
        d = (sub[f'{meth}_delay_h'] + shift)[sub[f'{meth}_det'] == True]
        rows.append(dict(scenario=l, method=meth, n=n, detected=k, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi,
                         delay_median_h=d.median() if len(d) else np.nan, delay_q25_h=d.quantile(.25) if len(d) else np.nan,
                         delay_q75_h=d.quantile(.75) if len(d) else np.nan, delay_p95_h=d.quantile(.95) if len(d) else np.nan))
T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(R, 'T2_detection.csv'), index=False)

# ---- T3: false alerts -------------------------------------------------------------------------------
rows = []
for meth in METHODS:
    f = fa[fa.method == meth]
    per = f['total'].values / NS
    bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    r = dict(method=meth, false_alerts_per_sif_year=per.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
             false_alerts_per_plant_year=f['total'].mean(), true_alert_edges_per_plant_year=f['true_edges'].mean(),
             alert_time_fraction=f['alert_frac'].mean())
    for c, nm in (('n6', 'undocumented_benign_change'), ('n2', 'authorised_change'), ('n3', 'proof_test'), ('s1', 'benign_bypass'), ('n4', 'process_demand'), ('other', 'other')):
        r['cause_' + nm] = f[c].sum() / max(1, f['total'].sum())
    for i, nm in enumerate(['normal', 'caution', 'escalate', 'halt']):
        r['time_frac_AL_' + nm] = f[f'level_frac_{i}'].mean() if f'level_frac_{i}' in f and f[f'level_frac_{i}'].notna().any() else np.nan
    for i in range(5):
        r[f'time_frac_S{i}'] = f[f'sev_frac_{i}'].mean() if f'sev_frac_{i}' in f and f[f'sev_frac_{i}'].notna().any() else np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(R, 'T3_false_alerts.csv'), index=False)

# ---- T4: severity reached per scenario (B3 linear vs B4 refined) -----------------------------
rows = []
bins = [-1, 0.2, 0.4, 0.6, 0.8, 2]
for l in ['S1', 'N3', 'N2', 'N4', 'N6', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S9', 'A1', 'A2', 'A3']:
    sub = ep[has(l) & ~ep['host']]
    for meth in ('B3', 'M1', 'B4'):
        sc = sub[f'{meth}_score'].values + 1e-6
        h = np.histogram(sc, bins=bins)[0] / max(1, len(sc))
        r = dict(label=l, method=meth, n=len(sub), score_mean=sub[f'{meth}_score'].mean(), score_median=sub[f'{meth}_score'].median(),
                 score_p05=sub[f'{meth}_score'].quantile(.05), score_p95=sub[f'{meth}_score'].quantile(.95))
        r.update({f'S{i}': h[i] for i in range(5)})
        al = sub[f'{meth}_almax']
        r.update({f'AL{i}': float((al == i).mean()) for i in range(4)})
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(R, 'T4_severity_by_scenario.csv'), index=False)

# ---- T5: ranking quality (abnormal vs benign episodes) -----------------------------------------
lab = ep['labels']
is_adv = lab.str.contains('A1|A2|A3')
is_pos = lab.str.contains('S2|S3|S4|S5|S6|S7|S9') & ~is_adv
is_neg = lab.isin(['S1', 'N2', 'N3', 'N4', 'N6']) & ~ep['host']
use = is_pos | is_neg
rows = []
for meth in METHODS:
    y = is_pos[use].values.astype(int); s = ep.loc[use, f'{meth}_score'].values
    auc = roc_auc_score(y, s); ap = average_precision_score(y, s)
    yrs = ep.loc[use, 'year'].values; uy = np.unique(yrs)
    idx_by = {u: np.where(yrs == u)[0] for u in uy}
    ba, bp = [], []
    for _ in range(300):
        pick = np.concatenate([idx_by[u] for u in rng.choice(uy, len(uy))])
        ba.append(roc_auc_score(y[pick], s[pick])); bp.append(average_precision_score(y[pick], s[pick]))
    # malicious-change triage: S4 against undocumented benign changes
    m2 = (lab == 'S4') | (lab == 'N6')
    y2 = (lab[m2] == 'S4').astype(int).values; s2 = ep.loc[m2, f'{meth}_score'].values
    rows.append(dict(method=meth, n_pos=int(y.sum()), n_neg=int((1 - y).sum()), roc_auc=auc, roc_auc_lo=np.percentile(ba, 2.5), roc_auc_hi=np.percentile(ba, 97.5),
                     avg_precision=ap, ap_lo=np.percentile(bp, 2.5), ap_hi=np.percentile(bp, 97.5),
                     auc_S4_vs_undocumented=roc_auc_score(y2, s2) if len(np.unique(s2)) > 1 else 0.5))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T5_ranking.csv'), index=False)

# ---- T5b: precision of the top tier (Critical >= 0.8) and of the checksum alarm ----------------
rows = []
changes = ep[lab.isin(['S4', 'S5', 'N6', 'A3'])]
for meth, thr, name in (('B2', 0.5, 'B2 checksum alarm (single tier)'), ('B4', 0.6, 'B4 High or above (>=0.6)'), ('B4', 0.8, 'B4 Critical (>=0.8)'),
                        ('M1', 0.6, 'M1 alert (>=0.6)'), ('B3', 0.6, 'B3 alert (>=0.6)')):
    hit = changes[f'{meth}_score'] >= thr
    tp = int((hit & changes['labels'].isin(['S4', 'S5', 'A3'])).sum()); fp = int((hit & (changes['labels'] == 'N6')).sum())
    rows.append(dict(tier=name, alerts_per_plant_year=(tp + fp) / n_years, malicious=tp, undocumented_benign=fp, precision=tp / max(1, tp + fp),
                     recall_S4=float((changes.loc[changes['labels'] == 'S4', f'{meth}_score'] >= thr).mean()),
                     recall_S5=float((changes.loc[changes['labels'] == 'S5', f'{meth}_score'] >= thr).mean())))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T5b_tier_precision.csv'), index=False)

# ---- T6: advisory lead time for overruns and escalation burden on benign bypasses -------------
rows = []
s2 = ep[has('S2')]
for meth in ('B3', 'B4'):
    lead = -s2[f'{meth}_esc_delay_h']
    rows.append(dict(method=meth, quantity='lead time of ESCALATE before window expiry, overruns [h]', n=len(s2), mean=lead.mean(), median=lead.median(),
                     q25=lead.quantile(.25), q75=lead.quantile(.75)))
    leadf = lead / s2['tw']
    rows.append(dict(method=meth, quantity='same, as fraction of approved window', n=len(s2), mean=leadf.mean(), median=leadf.median(), q25=leadf.quantile(.25), q75=leadf.quantile(.75)))
    s1 = ep[(lab == 'S1') & ~ep['host']]
    for lv, nm in ((1, 'CAUTION'), (2, 'ESCALATE'), (3, 'HALT')):
        rows.append(dict(method=meth, quantity=f'share of benign in-window bypasses whose highest level is {nm}', n=len(s1), mean=float((s1[f'{meth}_almax'] == lv).mean())))
rows.append(dict(method='B1', quantity='lead time of timer alarm before expiry [h]', n=len(s2), mean=0.0, median=0.0, q25=0.0, q75=0.0))
ov = s2['dur'] / s2['tw']
rows.append(dict(method='-', quantity='overrun size (duration / approved window)', n=len(s2), mean=ov.mean(), median=ov.median(), q25=ov.quantile(.25), q75=ov.quantile(.75)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T6_lead_time.csv'), index=False)

# ---- T7: agreement with the LOPA reference ---------------------------------------------------------
byp = (lab.str.contains('S1|S2|S3|S9|N3') | (lab == 'S4')) & ~is_adv
sub = ep[byp & (ep['lopa_peak'] > 0)]
rows = []
ep['B4xK_score'] = ep['B4_score'] * plant.hazard_rate[ep['sif'].values] / plant.hazard_rate.max()
ep['B4xK_int'] = ep['B4_int'] * plant.hazard_rate[ep['sif'].values] / plant.hazard_rate.max()
sub = ep[byp & (ep['lopa_peak'] > 0)]
for meth in MAIN + ['B4-noCouple', 'B4-noOB', 'B4-noChain', 'B4xK']:
    r1 = spearmanr(sub[f'{meth}_score'], sub['lopa_peak']).correlation
    r2 = spearmanr(sub[f'{meth}_int'], sub['lopa_int']).correlation
    k1 = kendalltau(sub[f'{meth}_score'], sub['lopa_peak']).correlation
    yrs = sub['year'].values; uy = np.unique(yrs); idx_by = {u: np.where(yrs == u)[0] for u in uy}
    a = sub[f'{meth}_score'].values; b = sub['lopa_peak'].values
    bs = []
    for _ in range(200):
        pick = np.concatenate([idx_by[u] for u in rng.choice(uy, len(uy))])
        bs.append(spearmanr(a[pick], b[pick]).correlation)
    # within one SIF the demand rate is fixed, so this isolates how well the score tracks protection state
    within = [spearmanr(g[f'{meth}_score'], g['lopa_peak']).correlation for _, g in sub.groupby('sif') if g['lopa_peak'].nunique() > 1 and g[f'{meth}_score'].nunique() > 1]
    rows.append(dict(method=meth, n=len(sub), spearman_peak=r1, spearman_peak_lo=np.nanpercentile(bs, 2.5), spearman_peak_hi=np.nanpercentile(bs, 97.5),
                     kendall_peak=k1, spearman_time_integrated=r2, spearman_peak_within_sif_mean=float(np.nanmean(within)) if within else np.nan))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T7_lopa_agreement.csv'), index=False)
rows = []
for meth in ('B3', 'B4'):
    for lv, nm in ((1, 'CAUTION'), (2, 'ESCALATE'), (3, 'HALT')):
        g = sub[sub[f'{meth}_almax'] == lv]
        if len(g):
            rows.append(dict(method=meth, advisory=nm, n=len(g), lopa_peak_median_per_yr=g['lopa_peak'].median() * 8760, lopa_peak_q25_per_yr=g['lopa_peak'].quantile(.25) * 8760,
                             lopa_peak_q75_per_yr=g['lopa_peak'].quantile(.75) * 8760, lopa_peak_geomean_per_yr=float(np.exp(np.log(g['lopa_peak']).mean()) * 8760),
                             lopa_int_median=g['lopa_int'].median()))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T7b_lopa_by_advisory.csv'), index=False)
sub.sample(min(len(sub), 6000), random_state=1)[['labels', 'sif', 'tw', 'dur', 'cs', 'lopa_peak', 'lopa_int', 'B1_score', 'B3_score', 'M1_score', 'B4_score', 'B4xK_score', 'B3_almax', 'B4_almax']].to_csv(
    os.path.join(R, 'F6_data_rrs_vs_lopa_sample.csv'), index=False)

# ---- T8: latent time of a compromised SIF and expected unmitigated events ----------------------
rows = []
resp = P['response_h']
for l in ['S4', 'S5', 'A1', 'A2', 'A3']:
    sub = ep[lab == l]
    hz = plant.hazard_rate[sub['sif'].values]                  # hazardous-event frequency while that SIF is failed [1/yr]
    for meth in MAIN:
        det = sub[f'{meth}_det'].values.astype(bool)
        lat = np.where(det, np.minimum(sub[f'{meth}_delay_h'].fillna(0).values + resp, sub['to_next_pt_h'].values), sub['to_next_pt_h'].values)
        rows.append(dict(scenario=l, method=meth, n=len(sub), detected_rate=det.mean(), latent_mean_h=lat.mean(), latent_median_h=np.median(lat),
                         latent_p95_h=np.percentile(lat, 95), expected_unmitigated_events_per_incident=float((hz * lat / 8760).mean())))
    lat0 = sub['to_next_pt_h'].values
    rows.append(dict(scenario=l, method='none (proof test only)', n=len(sub), detected_rate=0.0, latent_mean_h=lat0.mean(), latent_median_h=np.median(lat0),
                     latent_p95_h=np.percentile(lat0, 95), expected_unmitigated_events_per_incident=float((hz * lat0 / 8760).mean())))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T8_latent_exposure.csv'), index=False)

# ---- T9: ablation ----------------------------------------------------------------------------------
rows = []
for meth in ABL:
    r = dict(variant=meth)
    for l in ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S9']:
        r[f'det_{l}'] = float(ep.loc[has(l), f'{meth}_det'].mean())
    r['det_all_abnormal'] = float(ep.loc[is_pos, f'{meth}_det'].mean())
    r['S4_score_mean'] = float(ep.loc[lab == 'S4', f'{meth}_score'].mean())
    r['S4_critical_share'] = float((ep.loc[lab == 'S4', f'{meth}_score'] >= 0.8).mean())
    r['false_alerts_per_sif_year'] = float(fa.loc[fa.method == meth, 'total'].mean() / NS)
    y = is_pos[use].values.astype(int)
    r['avg_precision'] = average_precision_score(y, ep.loc[use, f'{meth}_score'].values)
    r['roc_auc'] = roc_auc_score(y, ep.loc[use, f'{meth}_score'].values)
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(R, 'T9_ablation.csv'), index=False)

# ---- T10: adversarial cases and feed loss ----------------------------------------------------------
rows = []
for l in ['A1', 'A2', 'A3']:
    sub = ep[lab == l]
    for meth in MAIN:
        d = sub.loc[sub[f'{meth}_det'] == True, f'{meth}_delay_h']
        clean = sub[sub['host_violation'] != True] if l in ('A1', 'A2') else sub
        rows.append(dict(case=l, description=SCENARIOS[l], method=meth, n=len(sub), detected_rate=float(sub[f'{meth}_det'].mean()),
                         n_host_without_violation=len(clean), detected_rate_host_without_violation=float(clean[f'{meth}_det'].mean()),
                         delay_median_h=d.median() if len(d) else np.nan, delay_p95_h=d.quantile(.95) if len(d) else np.nan,
                         score_mean=float(sub[f'{meth}_score'].mean())))
a3 = ep[lab == 'A3']
rows.append(dict(case='A3', description='time from change to restoration of the data feed [h]', method='-', n=len(a3), delay_median_h=(a3['feed_restore'] - a3['tref']).median(),
                 delay_p95_h=(a3['feed_restore'] - a3['tref']).quantile(.95)))
s8 = ep[lab == 'S8']
rows.append(dict(case='S8', description='benign data-feed outages: duration [h]; all flagged reduced-confidence by heartbeat', method='-', n=len(s8),
                 delay_median_h=(s8['t1'] - s8['t0']).median(), delay_p95_h=(s8['t1'] - s8['t0']).quantile(.95)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'T10_adversarial_and_feed_loss.csv'), index=False)

# ---- S6 flooding: detection against intensity ---------------------------------------------------
s6 = ep[lab == 'S6'].copy()
s6['rate_bin'] = pd.cut(s6['rate'], [0, 10, 20, 40, 61])
g = s6.groupby('rate_bin', observed=True).agg(n=('B4_det', 'size'), B4_detected=('B4_det', 'mean'), B4_delay_median_h=('B4_delay_h', 'median'), B3_detected=('B3_det', 'mean')).reset_index()
g.to_csv(os.path.join(R, 'T2b_flood_by_intensity.csv'), index=False)
print('done', n_years, 'plant-years,', len(ep), 'episodes')

# ---- T13: soft-PLC passivity (only if the Tier B runs exist) --------------------------------------
if os.path.exists(os.path.join(R, 'raw_softplc_runs.csv')):
    from scipy.stats import ks_2samp, mannwhitneyu
    r = pd.read_csv(os.path.join(R, 'raw_softplc_runs.csv')); sc = pd.read_csv(os.path.join(R, 'raw_softplc_scans.csv.gz'))
    order = ['baseline', 'mirror (passive)', 'read-only poll 1 Hz', 'read-only poll 20 Hz']
    base = sc[sc.condition == 'baseline']; rows = []
    for c in order:
        g = sc[sc.condition == c]; rr = r[r.condition == c]
        ks = ks_2samp(base.jitter_us, g.jitter_us) if c != 'baseline' else None
        mw = mannwhitneyu(r[r.condition == 'baseline'].jitter_p99_us, rr.jitter_p99_us) if c != 'baseline' else None
        rows.append(dict(condition=c, runs=len(rr), scans=len(g), jitter_mean_us=g.jitter_us.mean(), jitter_p50_us=g.jitter_us.median(),
                         jitter_p95_us=g.jitter_us.quantile(.95), jitter_p99_us=g.jitter_us.quantile(.99), jitter_p999_us=g.jitter_us.quantile(.999),
                         jitter_max_us=g.jitter_us.max(), exec_mean_us=g.exec_us.mean(), exec_p99_us=g.exec_us.quantile(.99),
                         scans_late_over_1ms=int((g.jitter_us > 1000).sum()), ks_D_jitter_vs_baseline=ks.statistic if ks else np.nan,
                         ks_p_jitter=ks.pvalue if ks else np.nan, mannwhitney_p_run_p99=mw.pvalue if mw else np.nan,
                         supervisor_tcp_sessions_to_plc=int(rr.plc_tcp_peers.iloc[0] - 1), supervisor_bytes_to_plc_per_run=rr.supervisor_bytes_to_plc.mean(),
                         plc_requests_per_run=rr.plc_requests_total.mean(), write_requests=int(rr.plc_write_requests.sum()),
                         bypass_seen_latency_s=rr.bypass_latency_s.mean(), change_seen_latency_s=rr.change_latency_s.mean(),
                         change_seen_latency_max_s=rr.change_latency_s.max(),
                         coupled_flag_raised=f"{int((rr.coupled_flag == True).sum())}/{len(rr)}" if c != 'baseline' else ''))
    pd.DataFrame(rows).to_csv(os.path.join(R, 'T13_softplc_passivity.csv'), index=False)
    runs = {(c, k): g.jitter_us.values for (c, k), g in sc.groupby(['condition', 'rep'])}
    reps = sorted(r.rep.unique()); rows = []
    for c in order:
        d = np.array([ks_2samp(runs[('baseline', a)], runs[(c, b)]).statistic for a in reps for b in reps if not (c == 'baseline' and a >= b)])
        rows.append(dict(comparison='baseline run vs baseline run (noise floor)' if c == 'baseline' else f'baseline run vs {c} run', n_pairs=len(d),
                         ks_D_median=np.median(d), ks_D_min=d.min(), ks_D_max=d.max()))
    pd.DataFrame(rows).to_csv(os.path.join(R, 'T13b_softplc_run_pair_ks.csv'), index=False)
