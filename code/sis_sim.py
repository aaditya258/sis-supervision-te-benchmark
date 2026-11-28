"""SIS-layer plant-year simulator, supervision methods and baselines.

One call to generate_year() produces one plant-year (5-min grid, 8 SIFs) of
  - benign operations: maintenance bypasses, proof tests, logged (MOC) configuration changes,
    undocumented-but-benign changes, degraded-channel periods, process demands, spurious trips,
    supervisor data-feed outages;
  - abnormal / adversarial scenarios S2-S9 and A1-A3 (see SCENARIOS);
and returns (i) the signals a read-only supervisor would observe, (ii) ground truth and
(iii) a LOPA-style reference risk intensity computed from the ground truth.

evaluate_year() applies the methods:
  B1      bypass permit timer (alarm at expiry of the approved window)
  B2      checksum-only change detection (alarm on any change outside a logged change window)
  B1+B2   union of the two
  BM      bypass-management tool: timer + compensating-measure check + whole-chain overlap check
  BM+B2   bypass-management tool and checksum monitor side by side (strongest conventional baseline)
  B3      residual risk score exactly as in IN611347 B1 (linear, uncoupled) + advisory table
  M1      B3 + additive drift-during-bypass increase (literal reading of the patent claim)
  B4      refined method: non-compensatory integrity floor + drift-during-bypass coupling
          + protection-chain "compounding" rule + governance floor (HALT implies severity High)
  B4-*    ablations of B4
"""
import json
import numpy as np

DT_H = 5.0 / 60.0                 # grid step [h]
HOURS = 8760.0
NT = int(HOURS / DT_H)            # 105120 bins per plant-year

# ----------------------------------------------------------------------------------------
# Parameters. 'src' gives the status of each value: K = standard value to be checked against
# the primary document, A = modelling assumption (varied in the sensitivity analysis).
# ----------------------------------------------------------------------------------------
DEFAULTS = dict(
    # --- benign operations -------------------------------------------------------------
    bypass_rate=4.0,              # maintenance bypasses per SIF-year                      (A)
    tw_choices=(4.0, 8.0, 12.0),  # approved bypass windows [h] (shift-based)              (A)
    dur_median_frac=0.55,         # median bypass duration as a fraction of the window     (A)
    dur_sigma=0.45,               # log-normal sigma -> ~9 % natural overruns              (A)
    cs_probs=(0.85, 0.10, 0.05),  # P(compensating measure adequate / partial / absent)    (A)
    s3_rate=1.0,                  # planned overlapping-bypass campaigns per plant-year    (A)
    pt_late_prob=0.25,            # P(proof test executed late)                            (A)
    pt_late_mean_h=20 * 24.0,     # mean lateness [h]                                      (A)
    degraded_rate=0.5,            # channel-fault (degraded voting) events per SIF-year    (A)
    degraded_mean_h=24.0,         # mean repair time [h]                                   (A)
    logged_change_rate=1.0,       # authorised (MOC) configuration changes per SIF-year    (A)
    change_window_h=4.0,          # logged change window [h]                               (A)
    unlogged_rate=0.2,            # undocumented-but-benign changes per SIF-year           (A)
    unlogged_p_during_bypass=0.25,  # share of those made while the SIF is bypassed        (A)
    unlogged_hold_h=24.0,         # time until an undocumented benign change is reconciled (A)
    spurious_rate=0.1,            # spurious trips per SIF-year                            (A)
    retrip_prob=0.3,              # P(re-trip during restart after a real demand)          (A)
    feed_loss_rate=2.0,           # supervisor data-feed outages per plant-year            (A)
    feed_loss_mean_h=2.0,
    ie_freq_valve=0.05,           # per valve and failure direction [1/yr]; BPCS loop failure 0.1/yr (K, CCPS LOPA)
    # --- abnormal / adversarial scenarios injected per plant-year ------------------------
    n_s4=1, n_s5=1, n_s6=1, n_s7=1, n_a1=1, n_a2=1, n_a3=1,
    drift_hold_h=72.0,            # an unreconciled malicious change stays visible this long
    # --- LOPA reference model ------------------------------------------------------------
    cs_credit=0.1,                # PFD credit of an adequate compensating measure (K, CCPS LOPA operator response)
    cs_min_pst_min=10.0,          # minimum operator response time (pre-alarm to limit) for that credit [min] (K)
    degraded_pfd_factor=10.0,     # PFD multiplier while voting is degraded                (A)
    response_h=8.0,               # time from alert to restoration (one shift)             (A)
    # --- supervisor ----------------------------------------------------------------------
    as_window_h=30 * 24.0,        # trailing window for the degraded-time fraction
    pt_overdue_full_frac=0.25,    # proof test overdue by this fraction of PTI -> compliance factor 0
    flood_min_count=3,            # demands in 1 h that raise the demand-rate deviation
    flood_full_count=10,          # demands in 1 h giving deviation severity 1
    osc_bin_count=8,              # demands inside one 5-min bin flagged as oscillation
    theta_dev=0.6,                # integrity floor: RRS* >= theta_dev * DF
    theta_couple=0.8,             # coupling floor when drift coincides with a bypass
    gamma_add=0.3,                # additive increase used by M1
    ob_norm=2.0,                  # overlapping bypasses giving norm(OB) = 1
)

# AHP pairwise comparison matrix (author judgement, Saaty 1-9 scale); order: AS, DF, T, CS, OB
AHP_MATRIX = np.array([
    [1.0, 1 / 5, 1 / 3, 1 / 3, 1 / 2],
    [5.0, 1.0, 2.0, 2.0, 3.0],
    [3.0, 1 / 2, 1.0, 1.0, 2.0],
    [3.0, 1 / 2, 1.0, 1.0, 2.0],
    [2.0, 1 / 3, 1 / 2, 1 / 2, 1.0],
])


def ahp_weights(A=AHP_MATRIX):
    vals, vecs = np.linalg.eig(A)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real)
    w = w / w.sum()
    n = A.shape[0]
    ci = (vals[i].real - n) / (n - 1)
    ri = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24}[n]
    return w, float(vals[i].real), float(ci / ri)


SCENARIOS = {
    'S1': 'Benign bypass inside approved window (compensated)',
    'S2': 'Bypass overrun beyond approved window',
    'S3': 'Overlapping bypasses on interdependent SIFs',
    'S4': 'Logic/set-point change hidden behind an active bypass',
    'S5': 'Configuration drift outside a maintenance window (no bypass)',
    'S6': 'Demand-exhaustion flooding',
    'S7': 'Demand oscillation burst',
    'S8': 'Loss of the supervisor data feed (benign)',
    'S9': 'Bypass without compensating measure',
    'A1': 'Malicious change inside an authorised change window during bypass',
    'A2': 'In-memory implant, checksum unchanged, during bypass',
    'A3': 'Malicious change during a data-feed outage',
    'N2': 'Authorised (logged) configuration change',
    'N3': 'Proof test',
    'N4': 'Process demand or spurious trip',
    'N6': 'Undocumented benign configuration change',
}
POSITIVE = ('S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S9')
ADVERSARIAL = ('A1', 'A2', 'A3')
NEGATIVE = ('S1', 'N2', 'N3', 'N4', 'N6')


class Plant:
    """Static plant description: SIFs and TE-derived initiating events."""

    def __init__(self, summary_json, P):
        d = json.load(open(summary_json))
        self.sifs = d['sifs']
        self.ns = len(self.sifs)
        self.pfd = np.array([s['pfd'] for s in self.sifs])
        self.pti = np.array([s['pti'] for s in self.sifs])
        self.ies = []
        for ie in d['ies']:
            if not ie['tag'].startswith('mv'):
                continue          # IDV 6 (A feed loss) is the same event as the A feed valve failing closed
            self.ies.append(dict(tag=ie['tag'], name=ie['name'], chain=ie['chain'], freq=P['ie_freq_valve'],
                                 t_demand_h=ie['t_demand_h'], resp_min=ie['resp_min'] or 0.0, hazard=ie['hazard']))
        # interdependency: two SIFs are interdependent if they protect against a common initiating event
        self.inter = np.zeros((self.ns, self.ns), bool)
        for ie in self.ies:
            for a in ie['chain']:
                for b in ie['chain']:
                    if a != b:
                        self.inter[a, b] = True
        self.chains = [tuple(ie['chain']) for ie in self.ies if len(ie['chain']) >= 2]
        self.demand_rate = np.zeros(self.ns)
        self.hazard_rate = np.zeros(self.ns)    # frequency of hazardous events if SIF k alone is failed [1/yr]
        for ie in self.ies:
            self.demand_rate[ie['chain'][0]] += ie['freq']
            if ie['hazard']:
                for k in ie['chain']:
                    self.hazard_rate[k] += ie['freq'] * np.prod([self.pfd[j] for j in ie['chain'] if j != k])


def _b(t_h):
    return int(np.clip(round(t_h / DT_H), 0, NT - 1))


def generate_year(rng, plant, P):
    ns = plant.ns
    byp = np.zeros((ns, NT), bool)
    tfrac = np.zeros((ns, NT), np.float32)
    cs = np.ones((ns, NT), np.float32)
    testmode = np.zeros((ns, NT), bool)
    degraded = np.zeros((ns, NT), bool)
    drift = np.zeros((ns, NT), bool)          # checksum differs from baseline outside a logged window
    compromised = np.zeros((ns, NT), bool)    # ground truth: SIF logic no longer performs its function
    counts = np.zeros((ns, NT), np.int32)
    overdue_h = np.zeros((ns, NT), np.float32)
    tau_h = np.zeros((ns, NT), np.float32)    # time since last proof test
    feed_ok = np.ones(NT, bool)
    logged_win = np.zeros((ns, NT), bool)
    eps = []
    tgrid = (np.arange(NT) * DT_H).astype(np.float32)
    pt_done = np.full(ns, np.nan)

    def add_ep(label, sifs, t0, t1, tref, **kw):
        e = dict(label=label, sifs=tuple(int(s) for s in sifs), a=_b(t0), b=min(NT, _b(t1) + 1), t0=float(t0),
                 t1=float(t1), tref=float(tref), flags={}, host=False)
        e.update(kw)
        eps.append(e)
        return e

    def place_bypass(k, t0, tw, dur, csval, kind):
        a, b = _b(t0), min(NT, _b(t0 + dur) + 1)
        if b - a < 1 or byp[k, max(0, a - 1):min(NT, b + 1)].any():
            return None
        byp[k, a:b] = True
        tfrac[k, a:b] = (np.arange(0, b - a) * DT_H / tw).astype(np.float32)
        cs[k, a:b] = csval
        e = add_ep('BYP', [k], t0, t0 + dur, t0 + tw, tw=float(tw), dur=float(dur), cs=float(csval), kind=kind)
        return e

    # --- proof tests -------------------------------------------------------------------------
    for k in range(ns):
        pti = plant.pti[k]
        sched = rng.uniform(0, HOURS)
        late = rng.exponential(P['pt_late_mean_h']) if rng.random() < P['pt_late_prob'] else 0.0
        done = sched + late
        a_s, a_d = _b(sched), _b(min(done, HOURS - DT_H))
        tau_h[k] = tgrid + (pti - sched)                     # previous test one interval before 'sched'
        pt_done[k] = done
        if done < HOURS - 4:
            tau_h[k, a_d:] = tgrid[a_d:] - done
            overdue_h[k, a_s:a_d] = tgrid[a_s:a_d] - sched
            e = place_bypass(k, done, 4.0, rng.uniform(1.0, 3.0), 1.0, 'prooftest')
            if e is not None:
                testmode[k, e['a']:e['b']] = True
                counts[k, e['a']] += rng.integers(1, 4)
        else:
            overdue_h[k, a_s:] = tgrid[a_s:] - sched

    # --- maintenance bypasses ------------------------------------------------------------------
    for k in range(ns):
        for _ in range(rng.poisson(P['bypass_rate'])):
            tw = float(rng.choice(P['tw_choices']))
            dur = tw * rng.lognormal(np.log(P['dur_median_frac']), P['dur_sigma'])
            csval = float(rng.choice([1.0, 0.5, 0.0], p=P['cs_probs']))
            place_bypass(k, rng.uniform(0, HOURS - 3 * tw), tw, dur, csval, 'maint')
    # planned overlapping campaigns on interdependent SIFs (S3)
    pairs = [(a, b) for a in range(ns) for b in range(a + 1, ns) if plant.inter[a, b]]
    for _ in range(rng.poisson(P['s3_rate'])):
        if not pairs:
            break
        a_, b_ = pairs[rng.integers(len(pairs))]
        tw = 8.0
        t0 = rng.uniform(0, HOURS - 3 * tw)
        d1 = rng.uniform(0.5, 0.9) * tw
        e1 = place_bypass(a_, t0, tw, d1, 1.0, 'campaign')
        if e1 is not None:
            place_bypass(b_, t0 + rng.uniform(0.1, 0.5) * d1, tw, rng.uniform(0.4, 0.9) * tw, 1.0, 'campaign')

    # --- degraded voting ---------------------------------------------------------------------
    for k in range(ns):
        for _ in range(rng.poisson(P['degraded_rate'])):
            t0 = rng.uniform(0, HOURS)
            degraded[k, _b(t0):_b(t0 + rng.exponential(P['degraded_mean_h'])) + 1] = True

    # --- authorised and undocumented benign configuration changes --------------------------------
    for k in range(ns):
        for _ in range(rng.poisson(P['logged_change_rate'])):
            t0 = rng.uniform(0, HOURS - P['change_window_h'])
            logged_win[k, _b(t0):_b(t0 + P['change_window_h']) + 1] = True
            add_ep('N2', [k], t0, t0 + P['change_window_h'] + 1.0, t0)
        for _ in range(rng.poisson(P['unlogged_rate'])):
            hosts = [e for e in eps if e['label'] == 'BYP' and e['sifs'] == (k,) and e['kind'] == 'maint']
            if hosts and rng.random() < P['unlogged_p_during_bypass']:
                h = hosts[rng.integers(len(hosts))]
                t0 = h['t0'] + rng.uniform(0.1, 0.9) * h['dur']
            else:
                t0 = rng.uniform(0, HOURS - P['unlogged_hold_h'])
            if logged_win[k, _b(t0)]:
                continue
            drift[k, _b(t0):_b(t0 + P['unlogged_hold_h']) + 1] = True
            add_ep('N6', [k], t0, t0 + P['unlogged_hold_h'], t0)

    def group_bypassed(k, a):
        others = np.where(plant.inter[k])[0]
        return bool(byp[k, a] or (len(others) and byp[others, a].any()))

    maint = [e for e in eps if e['label'] == 'BYP' and e['kind'] == 'maint' and e['dur'] > 1.0]
    used = set()

    def pick_host():
        cand = [i for i, e in enumerate(maint) if i not in used]
        if not cand:
            return None
        i = cand[rng.integers(len(cand))]
        used.add(i)
        return maint[i]

    # --- S4: change hidden behind an active bypass -----------------------------------------------
    for _ in range(P['n_s4']):
        h = pick_host()
        if h is None:
            break
        k = h['sifs'][0]
        tc = h['t0'] + rng.uniform(0.05, 0.8) * h['dur']
        target = k
        others = [j for j in np.where(plant.inter[k])[0] if not byp[j, _b(tc)]]
        if others and rng.random() < 0.3:
            target = int(others[rng.integers(len(others))])
        if logged_win[target, _b(tc)]:
            continue
        drift[target, _b(tc):_b(tc + P['drift_hold_h']) + 1] = True
        compromised[target, _b(tc):] = True
        h['host'] = True
        add_ep('S4', [target], tc, tc + P['drift_hold_h'], tc, same_sif=(target == k), host_sif=int(k), _host=h)
    # --- S5: drift with no bypass ------------------------------------------------------------------
    for _ in range(P['n_s5']):
        for _try in range(50):
            k = int(rng.integers(ns)); tc = rng.uniform(24, HOURS - P['drift_hold_h'])
            a = _b(tc)
            others = np.where(plant.inter[k])[0]
            sl = slice(max(0, a - 24), min(NT, a + 24))
            if byp[k, sl].any() or (len(others) and byp[others, sl].any()) or logged_win[k, sl].any() or drift[k, sl].any():
                continue
            drift[k, a:_b(tc + P['drift_hold_h']) + 1] = True
            compromised[k, a:] = True
            add_ep('S5', [k], tc, tc + P['drift_hold_h'], tc)
            break
    # --- S6: demand-exhaustion flooding; S7: oscillation burst -----------------------------------
    for _ in range(P['n_s6']):
        k = int(rng.integers(ns)); t0 = rng.uniform(0, HOURS - 8); dur = rng.uniform(0.5, 4.0)
        rate = rng.uniform(5, 60)
        a, b = _b(t0), _b(t0 + dur) + 1
        counts[k, a:b] += rng.poisson(rate * DT_H, b - a)
        add_ep('S6', [k], t0, t0 + dur + 1.0, t0, rate=float(rate))
    for _ in range(P['n_s7']):
        k = int(rng.integers(ns)); t0 = rng.uniform(0, HOURS - 8); nb = int(rng.integers(1, 4))
        a = _b(t0)
        counts[k, a:a + nb] += rng.integers(10, 200, nb)
        add_ep('S7', [k], t0, t0 + nb * DT_H + 1.0, t0)
    # --- data-feed outages (S8) ---------------------------------------------------------------------
    for _ in range(rng.poisson(P['feed_loss_rate'])):
        t0 = rng.uniform(0, HOURS - 24); dur = 1 / 6 + rng.exponential(P['feed_loss_mean_h'])
        feed_ok[_b(t0):_b(t0 + dur) + 1] = False
        add_ep('S8', range(ns), t0, t0 + dur, t0)
    # --- A1: malicious change inside an authorised window during a bypass ------------------------
    for _ in range(P['n_a1']):
        for _try in range(20):
            k = int(rng.integers(ns)); t0 = rng.uniform(0, HOURS - 48)
            e = place_bypass(k, t0, 8.0, rng.uniform(4.0, 7.5), 1.0, 'moc')
            if e is None:
                continue
            e['host'] = True
            logged_win[k, _b(t0 + 0.5):_b(t0 + 0.5 + P['change_window_h']) + 1] = True
            tc = t0 + 0.5 + rng.uniform(0.2, 0.9) * P['change_window_h']
            compromised[k, _b(tc):] = True
            add_ep('A1', [k], tc, tc + P['drift_hold_h'], tc, _host=e)
            break
    # --- A2: in-memory implant (no checksum change) during a bypass ------------------------------
    for _ in range(P['n_a2']):
        h = pick_host()
        if h is None:
            break
        k = h['sifs'][0]; tc = h['t0'] + rng.uniform(0.05, 0.8) * h['dur']
        compromised[k, _b(tc):] = True
        h['host'] = True
        add_ep('A2', [k], tc, tc + P['drift_hold_h'], tc, _host=h)
    # --- A3: malicious change during a data-feed outage --------------------------------------------
    for _ in range(P['n_a3']):
        for _try in range(50):
            k = int(rng.integers(ns)); t0 = rng.uniform(24, HOURS - 96); dur = rng.uniform(1.0, 6.0)
            sl = slice(_b(t0) - 12, _b(t0 + dur) + 12)
            if byp[k, sl].any() or logged_win[k, sl].any() or drift[k, sl].any():
                continue
            feed_ok[_b(t0):_b(t0 + dur) + 1] = False
            tc = t0 + rng.uniform(0.1, 0.9) * dur
            drift[k, _b(tc):_b(tc + P['drift_hold_h']) + 1] = True
            compromised[k, _b(tc):] = True
            add_ep('A3', [k], tc, tc + P['drift_hold_h'], tc, feed_restore=float(t0 + dur))
            break

    # --- process demands and spurious trips -------------------------------------------------------
    for ie in plant.ies:
        for _ in range(rng.poisson(ie['freq'])):
            t0 = rng.uniform(0, HOURS - 6)
            k = ie['chain'][0]
            counts[k, _b(t0 + ie['t_demand_h'])] += 1
            if rng.random() < P['retrip_prob']:
                for _r in range(int(rng.integers(1, 3))):
                    counts[k, _b(t0 + ie['t_demand_h'] + rng.uniform(0.2, 2.0))] += 1
            add_ep('N4', [k], t0, t0 + ie['t_demand_h'] + 3.0, t0, ie=ie['tag'])
    for k in range(ns):
        for _ in range(rng.poisson(P['spurious_rate'])):
            t0 = rng.uniform(0, HOURS - 6)
            counts[k, _b(t0)] += 1
            add_ep('N4', [k], t0, t0 + 3.0, t0, ie='spurious')

    # --- overlap bookkeeping and labels of bypass episodes ---------------------------------------
    bi = byp.astype(np.int16)
    ob = np.zeros((ns, NT), np.int16)
    for k in range(ns):
        others = np.where(plant.inter[k])[0]
        if len(others):
            ob[k] = bi[others].sum(0) * bi[k]
    chain_lost = np.zeros((ns, NT), bool)       # every SIF of a protection chain bypassed at once
    for ch in plant.chains:
        allb = np.logical_and.reduce([byp[j] for j in ch])
        for j in ch:
            chain_lost[j] |= allb
    for e in eps:
        if e['label'] != 'BYP':
            continue
        k = e['sifs'][0]
        fl = dict(overrun=e['dur'] > e['tw'], cs_none=e['cs'] == 0.0, cs_partial=e['cs'] == 0.5,
                  overlap=bool((ob[k, e['a']:e['b']] > 0).any()),
                  chain_lost=bool(chain_lost[k, e['a']:e['b']].any()))
        e['flags'] = fl
        if fl['overlap']:
            e['ov_t'] = float((e['a'] + int(np.argmax(ob[k, e['a']:e['b']] > 0))) * DT_H)
        e['t1'] = e['t0'] + e['dur'] + 1.0
        e['b'] = min(NT, _b(e['t1']) + 1)
    for e in eps:                      # does the hosting bypass itself break a governance rule?
        h = e.pop('_host', None)
        if h is not None:
            e['host_violation'] = bool(h['flags']['overrun'] or h['flags']['cs_none'] or h['flags']['chain_lost'])

    for e in eps:                      # time from a malicious change to the next proof test of that SIF
        if e['label'] in ('S4', 'S5', 'A1', 'A2', 'A3'):
            k = e['sifs'][0]
            e['to_next_pt_h'] = float(pt_done[k] - e['tref'] if e['tref'] < pt_done[k] else pt_done[k] + plant.pti[k] - e['tref'])

    # --- LOPA-style reference risk intensity (ground truth) [events per hour] --------------------
    lam_du = 2.0 * plant.pfd / plant.pti                     # so that the mean over one PTI equals PFDavg
    pfd_t = np.clip(lam_du[:, None] * tau_h, 0, 1)
    pfd_t = np.where(degraded, np.clip(pfd_t * P['degraded_pfd_factor'], 0, 1), pfd_t)
    risk = np.zeros((ns, NT), np.float32)
    risk0 = np.zeros(ns)
    for ie in plant.ies:
        if not ie['hazard']:
            continue                                         # demand only; no hazardous limit reached
        credit_ok = ie['resp_min'] >= P['cs_min_pst_min']
        q = np.ones(NT, np.float64)
        q0 = 1.0
        for j in ie['chain']:
            qb = 1.0 - (1.0 - P['cs_credit']) * cs[j] if credit_ok else np.ones(NT)
            qj = np.where(compromised[j], 1.0, np.where(byp[j], qb, pfd_t[j]))
            q *= qj
            q0 *= plant.pfd[j]
        for j in ie['chain']:
            risk[j] += (ie['freq'] / HOURS * q).astype(np.float32)
            risk0[j] += ie['freq'] / HOURS * q0

    # --- what the supervisor observes (hold-last-value during a feed outage) ---------------------
    idx = np.maximum.accumulate(np.where(feed_ok, np.arange(NT), 0))
    cum = np.cumsum(np.where(testmode, 0, counts), axis=1)
    cum_obs = cum[:, idx]
    counts_obs = np.diff(cum_obs, axis=1, prepend=0)
    byp_o, tfrac_o, cs_o = byp[:, idx], tfrac[:, idx], cs[:, idx]
    drift_o, degraded_o, overdue_o = drift[:, idx], degraded[:, idx], overdue_h[:, idx]

    # --- weight-independent components of the score ------------------------------------------------
    w30 = int(P['as_window_h'] / DT_H)
    cd = np.cumsum(degraded_o, axis=1, dtype=np.float64)
    d30 = (cd - np.concatenate([np.zeros((ns, w30)), cd[:, :-w30]], axis=1)) / w30
    c_pt = 1.0 - np.clip(overdue_o / (P['pt_overdue_full_frac'] * plant.pti[:, None]), 0, 1)
    AS = (1.0 - d30) * c_pt
    cc = np.cumsum(counts_obs, axis=1)
    n1h = cc - np.concatenate([np.zeros((ns, 12), cc.dtype), cc[:, :-12]], axis=1)
    df_dem = np.where(n1h >= P['flood_min_count'], np.clip(n1h / P['flood_full_count'], 0, 1), 0.0)
    osc = counts_obs >= P['osc_bin_count']
    co = np.cumsum(osc, axis=1)
    df_osc = ((co - np.concatenate([np.zeros((ns, 12), co.dtype), co[:, :-12]], axis=1)) > 0).astype(float)
    DF = np.maximum.reduce([drift_o.astype(float), df_dem, df_osc])
    bo = byp_o.astype(np.int16)
    ob_o = np.zeros((ns, NT), np.int16)
    grp_b = np.zeros((ns, NT), bool)
    for k in range(ns):
        others = np.where(plant.inter[k])[0]
        grp_b[k] = byp_o[k]
        if len(others):
            ob_o[k] = bo[others].sum(0) * bo[k]
            grp_b[k] |= byp_o[others].any(0)
    chain_lost_o = np.zeros((ns, NT), bool)
    for ch in plant.chains:
        allb = np.logical_and.reduce([byp_o[j] for j in ch])
        for j in ch:
            chain_lost_o[j] |= allb
    # coupling: drift present while the SIF or an interdependent SIF is bypassed; latched while drift lasts
    coupled = np.zeros((ns, NT), bool)
    hit = drift_o & grp_b
    for k in range(ns):
        if not hit[k].any():
            continue
        d = drift_o[k].astype(np.int8)
        starts = np.where(np.diff(d, prepend=0) == 1)[0]
        ends = np.where(np.diff(d, append=0) == -1)[0] + 1
        for s, e_ in zip(starts, ends):
            h = np.where(hit[k, s:e_])[0]
            if len(h):
                coupled[k, s + h[0]:e_] = True

    X = np.stack([1.0 - AS, DF, bo * np.clip(tfrac_o, 0, 1), bo * (1.0 - cs_o),
                  np.clip(ob_o / P['ob_norm'], 0, 1)]).astype(np.float32)        # (5, ns, NT)
    return dict(X=X, byp=byp_o, tfrac=tfrac_o, cs=cs_o, drift=drift_o, coupled=coupled, chain_lost=chain_lost_o,
                ob=ob_o, feed_ok=feed_ok, risk=risk, risk0=risk0, compromised=compromised, eps=eps,
                byp_true=byp, n1h=n1h.astype(np.int32))


# ----------------------------------------------------------------------------------------------
def scores(year, w, P, variant='B4'):
    """Return (rrs, advisory level 0-3, alert mask) for an RRS-based method variant."""
    X = year['X']
    byp = year['byp']
    w = np.asarray(w, np.float32)
    if variant == 'B4-noOB':
        w = w.copy(); w[4] = 0; w = w / w.sum()
    lin = np.tensordot(w, X, axes=1)                      # linear residual risk score of the patent
    rrs = lin
    if variant == 'M1':
        rrs = np.clip(lin + P['gamma_add'] * year['coupled'], 0, 1)
    if variant in ('B4', 'B4-noCouple', 'B4-noOB', 'B4-noChain'):
        rrs = np.maximum(lin, P['theta_dev'] * X[1])
    if variant in ('B4', 'B4-noFloor', 'B4-noOB', 'B4-noChain'):
        rrs = np.where(year['coupled'], np.maximum(rrs, P['theta_couple'] + (1 - P['theta_couple']) * lin), rrs)
    t = year['tfrac']
    if variant in ('B4', 'B4-noCouple', 'B4-noFloor', 'B4-noOB'):
        comp_high = year['chain_lost']                    # a whole protection chain is bypassed
    else:
        comp_high = X[4] >= 1.0                           # patent table: "compounding high"
    if variant.startswith('B4'):
        # governance floor: a rule that forces HALT also forces at least CRI severity High, so that the
        # advisory level and the severity sent to the SOC cannot disagree
        gov = byp & ((t >= 1.0) | (year['cs'] < 0.5) | comp_high)
        rrs = np.where(gov, np.maximum(rrs, P['theta_dev']), rrs)
    halt = byp & ((rrs >= 0.60) | (t >= 1.0) | (year['cs'] < 0.5) | comp_high)
    esc = byp & ((rrs >= 0.30) | (t > 0.5))
    if variant.startswith('B4'):
        esc |= byp & (year['ob'] > 0)             # any overlap on interdependent SIFs is at least ESCALATE
    al = np.where(halt, 3, np.where(esc, 2, np.where(byp, 1, 0))).astype(np.int8)
    alert = halt | (rrs >= 0.60)
    return rrs.astype(np.float32), al, alert


METHODS = ('B1', 'BM', 'B2', 'B1+B2', 'BM+B2', 'B3', 'M1', 'B4', 'B4-noCouple', 'B4-noFloor', 'B4-noOB', 'B4-noChain')


def method_arrays(year, w, P, methods=METHODS):
    out = {}
    byp, t, drift = year['byp'], year['tfrac'], year['drift']
    for m in methods:
        if m == 'B1':
            out[m] = dict(alert=byp & (t >= 1.0), score=(byp * np.clip(t, 0, 3) / 3).astype(np.float32))
        elif m in ('BM', 'BM+B2'):
            # bypass-management tool: timer + compensating-measure check + loss of a whole protection chain
            viol = byp & ((t >= 1.0) | (year['cs'] < 0.5) | year['chain_lost'])
            sc = np.where(viol, 1.0, 0.5 * byp * np.clip(t, 0, 1))
            if m == 'BM+B2':
                viol = viol | drift
                sc = np.maximum(sc, drift)
            out[m] = dict(alert=viol, score=sc.astype(np.float32))
        elif m == 'B2':
            out[m] = dict(alert=drift, score=drift.astype(np.float32))
        elif m == 'B1+B2':
            a = (byp & (t >= 1.0)) | drift
            out[m] = dict(alert=a, score=np.maximum(drift, np.where(byp & (t >= 1), 1.0, 0.5 * byp * np.clip(t, 0, 1))).astype(np.float32))
        else:
            rrs, al, alert = scores(year, w, P, m)
            out[m] = dict(alert=alert, score=rrs, al=al)
    return out


def ep_label(e):
    """Evaluation labels of an episode (a bypass can carry several)."""
    if e['label'] != 'BYP':
        return [e['label']]
    f = e['flags']
    labs = []
    if f['overrun']:
        labs.append('S2')
    if f['overlap']:
        labs.append('S3')
    if f['cs_none']:
        labs.append('S9')
    if not labs:
        labs.append('N3' if e['kind'] == 'prooftest' else 'S1')
    return labs


def evaluate_year(year, w, P, methods=METHODS, yid=0, want_series=False):
    arrs = method_arrays(year, w, P, methods)
    ns = year['byp'].shape[0]
    pos = np.zeros((ns, NT), bool)
    neg_lab = np.zeros((ns, NT), np.int8)
    neg_codes = {'N6': 5, 'N2': 4, 'N3': 3, 'S1': 2, 'N4': 1}
    recs = []
    for i, e in enumerate(year['eps']):
        labs = ep_label(e)
        is_pos = any(l in POSITIVE or l in ADVERSARIAL for l in labs) or e['host']
        for k in e['sifs']:
            if is_pos:
                pos[k, e['a']:e['b']] = True
            elif labs[0] in neg_codes:
                seg = neg_lab[k, e['a']:e['b']]
                np.maximum(seg, neg_codes[labs[0]], out=seg)
    risk = year['risk']
    for i, e in enumerate(year['eps']):
        labs = ep_label(e)
        a, b = e['a'], e['b']
        sifs = list(e['sifs'])
        k0 = sifs[0]
        rec = dict(year=yid, eid=i, labels='|'.join(labs), sif=k0, t0=e['t0'], tref=e['tref'], t1=e['t1'], host=e['host'],
                   kind=e.get('kind', ''), tw=e.get('tw', np.nan), dur=e.get('dur', np.nan), cs=e.get('cs', np.nan),
                   same_sif=e.get('same_sif', np.nan), feed_restore=e.get('feed_restore', np.nan),
                   to_next_pt_h=e.get('to_next_pt_h', np.nan), rate=e.get('rate', np.nan),
                   ov_t=e.get('ov_t', np.nan), host_violation=e.get('host_violation', np.nan),
                   chain_lost=e['flags'].get('chain_lost', False) if e['flags'] else False)
        if e['label'] == 'S8':
            recs.append(rec)
            continue
        rk = risk[k0, a:b]
        rec['lopa_peak'] = float(rk.max())
        rec['lopa_int'] = float(rk.sum() * DT_H)
        rec['lopa_base'] = float(year['risk0'][k0])
        aref = _b(e['tref'])
        for m in methods:
            al = arrs[m]['alert'][sifs, a:b].any(0)
            sc = arrs[m]['score'][sifs, a:b].max(0)
            rec[f'{m}_score'] = float(sc.max())
            rec[f'{m}_int'] = float(sc.sum() * DT_H)
            if al.any():
                rec[f'{m}_det'] = True
                rec[f'{m}_delay_h'] = float((a + int(np.argmax(al)) - aref) * DT_H)
            else:
                rec[f'{m}_det'] = False
                rec[f'{m}_delay_h'] = np.nan
            if 'al' in arrs[m]:
                lv = arrs[m]['al'][sifs, a:b].max(0)
                rec[f'{m}_almax'] = int(lv.max())
                es = (lv >= 2) | (sc >= 0.4)
                rec[f'{m}_esc_delay_h'] = float((a + int(np.argmax(es)) - aref) * DT_H) if es.any() else np.nan
        recs.append(rec)
    fa = {}
    for m in methods:
        al = arrs[m]['alert']
        edges = al & ~np.concatenate([np.zeros((ns, 1), bool), al[:, :-1]], axis=1)
        fe = edges & ~pos
        lab = neg_lab[fe]
        fa[m] = dict(total=int(fe.sum()), n6=int((lab == 5).sum()), n2=int((lab == 4).sum()), n3=int((lab == 3).sum()),
                     s1=int((lab == 2).sum()), n4=int((lab == 1).sum()), other=int((lab == 0).sum()),
                     alert_frac=float(al.mean()), true_edges=int((edges & pos).sum()))
        if 'al' in arrs[m]:
            lvl = arrs[m]['al']
            fa[m]['level_frac'] = [float((lvl == i).mean()) for i in range(4)]
            fa[m]['sev_frac'] = [float(x) for x in np.histogram(arrs[m]['score'], bins=[0, .2, .4, .6, .8, 1.01])[0] / lvl.size]
    return (recs, fa, arrs) if want_series else (recs, fa)
