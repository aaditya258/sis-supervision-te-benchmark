"""SIF catalogue for the TE-based case study and extraction of initiating-event (IE) data
from the TE trajectory library.

Trip set-points are placed between the TE normal operating limits and the TE shutdown
limits of Downs & Vogel (1993, Table 6); the shutdown limits are treated as the hazardous
(loss-of-containment) thresholds that the SIS must prevent.
"""
import glob, json, os, sys
import numpy as np

# tag, measured variable column in library, direction, trip set-point, hazardous limit, SIL, PFDavg, proof-test interval [h]
SIFS = [
    dict(tag='SIF-01', name='Reactor pressure high-high (PAHH)',  col=1, sense='hi', trip=2950.0, limit=3000.0, alarm=2895.0, unit='kPa', sil=2, pfd=5e-3, pti=8760.0),
    dict(tag='SIF-02', name='Reactor level high-high (LAHH)',     col=3, sense='hi', trip=22.5,   limit=24.0,   alarm=21.3,   unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
    dict(tag='SIF-03', name='Reactor level low-low (LALL)',       col=3, sense='lo', trip=4.0,    limit=2.0,    alarm=11.8,   unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
    dict(tag='SIF-04', name='Separator level high-high (LAHH)',   col=4, sense='hi', trip=11.0,   limit=12.0,   alarm=9.0,    unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
    dict(tag='SIF-05', name='Separator level low-low (LALL)',     col=4, sense='lo', trip=2.0,    limit=1.0,    alarm=3.3,    unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
    dict(tag='SIF-06', name='Stripper level high-high (LAHH)',    col=5, sense='hi', trip=7.5,    limit=8.0,    alarm=6.6,    unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
    dict(tag='SIF-07', name='Stripper level low-low (LALL)',      col=5, sense='lo', trip=1.5,    limit=1.0,    alarm=3.5,    unit='m3',  sil=1, pfd=5e-2, pti=8760.0),
]
# A reactor temperature high-high function (trip 160 degC, limit 175 degC) was screened as well: under the
# decentralized control strategy of the simulator no initiating event reached its set-point before the
# reactor pressure limit, so it carries no demand and is not part of the catalogue.
SCREENED_OUT = dict(tag='TAHH', name='Reactor temperature high-high', col=2, sense='hi', trip=160.0, limit=175.0, alarm=150.0)
NS = len(SIFS)

IE_NAMES = {
    '6': 'A feed loss (IDV 6)', '18': 'Unknown disturbance (IDV 18)',
    'mv10_0': 'Reactor cooling-water valve fails closed', 'mv10_100': 'Reactor cooling-water valve fails open',
    'mv11_0': 'Condenser cooling-water valve fails closed', 'mv11_100': 'Condenser cooling-water valve fails open',
    'mv6_0': 'Purge valve fails closed', 'mv6_100': 'Purge valve fails open',
    'mv7_0': 'Separator underflow valve fails closed', 'mv7_100': 'Separator underflow valve fails open',
    'mv8_0': 'Stripper product valve fails closed', 'mv8_100': 'Stripper product valve fails open',
    'mv9_0': 'Stripper steam valve fails closed', 'mv9_100': 'Stripper steam valve fails open',
    'mv5_0': 'Compressor recycle valve fails closed', 'mv5_100': 'Compressor recycle valve fails open',
    'mv1_0': 'D feed valve fails closed', 'mv1_100': 'D feed valve fails open',
    'mv2_0': 'E feed valve fails closed', 'mv2_100': 'E feed valve fails open',
    'mv3_0': 'A feed valve fails closed', 'mv3_100': 'A feed valve fails open',
    'mv4_0': 'A/C feed valve fails closed', 'mv4_100': 'A/C feed valve fails open',
}

def analyse_run(path):
    z = np.load(path, allow_pickle=True)
    d = z['data']; onset = float(z['onset_h']); t = d[:, 0]
    post = t >= onset
    crossings = []
    for k, s in enumerate(SIFS):
        x = d[:, s['col']]
        hit = (x >= s['trip']) if s['sense'] == 'hi' else (x <= s['trip'])
        hit &= post
        if hit.any():
            crossings.append((float(t[np.argmax(hit)] - onset), k))
    crossings.sort()
    sd = float(z['shutdown_t'])
    # first pre-alarm (normal operating limit exceeded) after onset: start of the operator response time
    t_al = None
    for s_ in SIFS:
        x = d[:, s_['col']]
        hit = ((x >= s_['alarm']) if s_['sense'] == 'hi' else (x <= s_['alarm'])) & post
        if hit.any():
            ta = float(t[np.argmax(hit)] - onset)
            t_al = ta if t_al is None else min(t_al, ta)
    xT = d[:, SCREENED_OUT['col']]
    return dict(crossings=crossings, shutdown_h=(sd - onset) if np.isfinite(sd) else None, alarm_h=t_al,
                horizon_h=float(t[-1] - onset), tmax=float(xT[post].max()))

def build_summary(lib_dir, out_json, out_csv):
    by = {}
    for p in sorted(glob.glob(os.path.join(lib_dir, 'te_idv*_seed*.npz'))):
        tag = os.path.basename(p)[len('te_idv'):].rsplit('_seed', 1)[0]
        by.setdefault(tag, []).append(analyse_run(p))
    rows, ies = [], []
    for tag, runs in by.items():
        if tag not in IE_NAMES:
            continue
        sds = [r['shutdown_h'] for r in runs if r['shutdown_h'] is not None]
        times = {}
        for r in runs:
            for tt, k in r['crossings']:
                times.setdefault(k, []).append(tt)
        chain = sorted([(np.mean(v), k) for k, v in times.items() if len(v) > len(runs) / 2])
        if not chain:
            rows.append(dict(ie=tag, name=IE_NAMES[tag], n_runs=len(runs), demand='none', chain='', t_demand_h='', pst_min='',
                             operator_response_min='', reaches_hazard_limit=bool(sds),
                             Tmax_degC=round(float(np.max([r['tmax'] for r in runs])), 1), shutdown_h=round(float(np.mean(sds)), 3) if sds else ''))
            continue
        # chain: SIFs whose set-point is crossed in the majority of runs, ordered by mean crossing time
        t_dem = chain[0][0]
        pst = [(r['shutdown_h'] - r['crossings'][0][0]) * 60 for r in runs if r['shutdown_h'] is not None and r['crossings']]
        # operator response time available: pre-alarm to hazardous limit (censored at the horizon if no limit is reached)
        resp = [((r['shutdown_h'] if r['shutdown_h'] is not None else r['horizon_h']) - r['alarm_h']) * 60
                for r in runs if r['alarm_h'] is not None]
        ies.append(dict(tag=tag, name=IE_NAMES[tag], chain=[int(k) for _, k in chain],
                        chain_times_h=[float(tt) for tt, _ in chain], t_demand_h=float(t_dem),
                        pst_min=float(np.mean(pst)) if pst else None,
                        resp_min=float(np.mean(resp)) if resp else None, hazard=bool(sds),
                        tmax_degC=float(np.max([r['tmax'] for r in runs])),
                        pst_min_sd=float(np.std(pst)) if pst else None,
                        shutdown_h=float(np.mean(sds)) if sds else None, n_runs=len(runs)))
        rows.append(dict(ie=tag, name=IE_NAMES[tag], n_runs=len(runs), demand=SIFS[chain[0][1]]['tag'],
                         chain=' > '.join(SIFS[k]['tag'] for _, k in chain), t_demand_h=round(t_dem, 3),
                         pst_min=round(float(np.mean(pst)), 2) if pst else '',
                         operator_response_min=round(float(np.mean(resp)), 1) if resp else '',
                         reaches_hazard_limit=bool(sds), Tmax_degC=round(float(np.max([r['tmax'] for r in runs])), 1), shutdown_h=round(float(np.mean(sds)), 3) if sds else ''))
    json.dump(dict(sifs=SIFS, ies=ies), open(out_json, 'w'), indent=1)
    import csv
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows, ies

if __name__ == '__main__':
    rows, ies = build_summary(sys.argv[1], sys.argv[2], sys.argv[3])
    for r in rows:
        print(r)
