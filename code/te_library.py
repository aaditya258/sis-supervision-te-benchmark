"""Generate Tennessee Eastman (TE) closed-loop trajectories used as the process layer.

Simulator: jkitchin/tennessee-eastman-profbraatz (pure-Python port of the Downs & Vogel
Fortran code, BSD-3).  For every run we record the five variables on which the TE
shutdown limits are defined (Downs & Vogel 1993): reactor pressure, reactor temperature,
reactor / separator / stripper liquid volumes.

Usage: python te_library.py <TEP_SRC> <OUT_DIR> <hours> <seed_list> <idv_spec> [<idv_spec> ...]
  idv_spec: '0' (fault free), '6', or '4+11' for simultaneous disturbances.
  A control-valve failure (the LOPA initiating event "BPCS loop failure") is written
  'mv10=0' (XMV(10) reactor cooling water valve forced to 0 %) and can be combined, e.g. '0+mv7=100'.
"""
import sys, os, time
import numpy as np

def run(tep_src, out_dir, hours, seed, idvs, onset_h=1.0, rec_every=36, mv_force=None, tag=None):
    sys.path.insert(0, tep_src)
    from tep import TEPSimulator
    sim = TEPSimulator(random_seed=seed, backend='python')
    sim.initialize()
    n_steps = int(hours * 3600)
    onset = int(onset_h * 3600)
    rows = []
    shutdown_t = np.nan
    step = 0
    mv_force = mv_force or {}
    orig_calc = sim.controller.calculate
    state = {'on': False}
    def calc(xmeas, xmv, k):                      # valve failure: override controller output
        out = np.array(orig_calc(xmeas, xmv, k), dtype=float)
        if state['on']:
            for j, v in mv_force.items():
                out[j - 1] = v
        return out
    sim.controller.calculate = calc
    while step < n_steps:
        if step == onset:
            state['on'] = True
            for i in idvs:
                if i > 0:
                    sim.set_disturbance(i, 1)
        running = sim.step(rec_every)
        step += rec_every
        tp = sim.process._teproc
        xm = sim.get_measurements()
        rows.append((step / 3600.0, xm[6], xm[8], tp.vlr / 35.3145, tp.vls / 35.3145,
                     tp.vlc / 35.3145, xm[7], xm[11], xm[14]))
        if not running or sim.is_shutdown():
            shutdown_t = step / 3600.0
            break
    arr = np.array(rows)
    tag = tag or '+'.join(str(i) for i in idvs)
    np.savez_compressed(os.path.join(out_dir, f'te_idv{tag}_seed{seed}.npz'),
                        data=arr, idvs=np.array(idvs), seed=seed, onset_h=onset_h,
                        shutdown_t=shutdown_t,
                        columns=np.array(['t_h', 'P_reactor_kPa', 'T_reactor_C', 'V_reactor_m3',
                                          'V_separator_m3', 'V_stripper_m3', 'L_reactor_pct',
                                          'L_separator_pct', 'L_stripper_pct']))
    return shutdown_t, arr

if __name__ == '__main__':
    tep_src, out_dir, hours = sys.argv[1], sys.argv[2], float(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4].split(',')]
    os.makedirs(out_dir, exist_ok=True)
    for spec in sys.argv[5:]:
        idvs = [int(x) for x in spec.split('+') if not x.startswith('mv')] or [0]
        mvf = {int(x[2:].split('=')[0]): float(x.split('=')[1]) for x in spec.split('+') if x.startswith('mv')}
        for seed in seeds:
            t0 = time.time()
            sd, arr = run(tep_src, out_dir, hours, seed, idvs, mv_force=mvf, tag=spec.replace('=', '_'))
            print(f'idv={spec} seed={seed} shutdown_t={sd} Pmax={arr[:,1].max():.0f} Tmax={arr[:,2].max():.1f} '
                  f'Vr=[{arr[:,3].min():.1f},{arr[:,3].max():.1f}] Vs=[{arr[:,4].min():.1f},{arr[:,4].max():.1f}] '
                  f'Vc=[{arr[:,5].min():.1f},{arr[:,5].max():.1f}] ({time.time()-t0:.0f}s)', flush=True)
