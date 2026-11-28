"""Tier B: protocol-level passivity demonstration with a soft safety PLC (standard library only).

Processes
  PLC   cyclic scan (10 ms) of the seven SIFs + a read-only Modbus/TCP server (FC03/FC04 only; every
        write function code is answered with exception 01 and counted).
  TAP   transparent relay between HMI and PLC that copies the traffic into a one-way pipe. It stands
        in for a switch mirror (SPAN) port or an optical network tap.
  HMI   the legitimate client that already polls the SIS status map (0.5 s).
  SUP   the supervisor in one of three acquisition modes:
          off     not connected (baseline)
          mirror  decodes the copied HMI traffic only; it owns no socket towards the PLC
          poll    opens its own read-only Modbus/TCP session to the PLC (1 Hz or 20 Hz)

Measured: start-time jitter and execution time of every scan, bytes/requests the PLC received from
each peer, and the latency with which the supervisor sees (i) the bypass and (ii) a set-point change
made while the bypass is active (the coupled condition).

This is software evidence about the communication path only. It says nothing about electrical
isolation, and CPython is not a real-time runtime: absolute jitter values are not those of a safety PLC.
"""
import sys, os, time, socket, struct, threading, zlib, json, csv
import multiprocessing as mp
import numpy as np

SCAN_S = 0.010
N_SIF = 7
TRIPS = [2950.0, 22.5, 4.0, 11.0, 2.0, 7.5, 1.5]
SENSE = [1, 1, -1, 1, -1, 1, -1]
BASE = [2705.0, 16.5, 16.5, 4.9, 4.9, 4.4, 4.4]
# input-register map (16-bit): 0 scan counter lo, 1 scan counter hi, 2 mode, 3 bypass bitmap, 4 trip bitmap,
# 5-11 demand counters, 12-13 configuration checksum (CRC32), 14 set-point group id, 15 diagnostic-inhibit bitmap
N_REG = 16


def mbap(tid, pdu, uid=1):
    return struct.pack('>HHHB', tid, 0, len(pdu) + 1, uid) + pdu


def recv_exact(s, n):
    buf = b''
    while len(buf) < n:
        c = s.recv(n - len(buf))
        if not c:
            raise ConnectionError
        buf += c
    return buf


def read_frame(s):
    h = recv_exact(s, 7)
    tid, _, ln, uid = struct.unpack('>HHHB', h)
    return tid, uid, recv_exact(s, ln - 1), h


def plc_proc(port, dur, t_bypass, t_change, q, start_evt):
    reg = [0] * N_REG
    lock = threading.Lock()
    trips = list(TRIPS)
    stats = dict(peers={}, writes=0)
    stop = threading.Event()

    def checksum():
        return zlib.crc32(struct.pack('>7d', *trips) + bytes(SENSE.count(1)))

    def serve(conn, addr):
        key = f'{addr[0]}:{addr[1]}'
        st = stats['peers'].setdefault(key, dict(requests=0, bytes=0))
        try:
            while not stop.is_set():
                tid, uid, pdu, h = read_frame(conn)
                st['requests'] += 1; st['bytes'] += len(h) + len(pdu)
                fc = pdu[0]
                if fc in (3, 4):
                    a, n = struct.unpack('>HH', pdu[1:5])
                    with lock:
                        vals = reg[a:a + n]
                    conn.sendall(mbap(tid, struct.pack('>BB', fc, 2 * len(vals)) + struct.pack(f'>{len(vals)}H', *vals), uid))
                else:                                   # read-only map: refuse every write
                    stats['writes'] += 1
                    conn.sendall(mbap(tid, struct.pack('>BB', fc | 0x80, 1), uid))
        except Exception:
            pass
        finally:
            conn.close()

    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', port)); srv.listen(8); srv.settimeout(0.2)

    def acceptor():
        while not stop.is_set():
            try:
                c, a = srv.accept()
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=serve, args=(c, a), daemon=True).start()
            except socket.timeout:
                pass
    threading.Thread(target=acceptor, daemon=True).start()
    start_evt.wait()
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (4096, N_SIF))
    n_scan = int(dur / SCAN_S)
    jit = np.zeros(n_scan); exe = np.zeros(n_scan)
    bypass = 0; demand = [0] * N_SIF; ev = {}
    t0 = time.perf_counter()
    for i in range(n_scan):
        sched = t0 + i * SCAN_S
        while True:
            now = time.perf_counter()
            if now >= sched:
                break
            time.sleep(min(0.0005, sched - now))
        ts = time.perf_counter()
        jit[i] = ts - sched
        el = ts - t0
        if 't_bypass' not in ev and el >= t_bypass:
            bypass |= 1; ev['t_bypass'] = time.time()
        if 't_change' not in ev and el >= t_change:
            trips[0] = 2999.0; ev['t_change'] = time.time()     # set-point moved to just below the limit
        x = [BASE[k] * (1 + 0.002 * noise[i % 4096, k]) for k in range(N_SIF)]
        tripbits = 0
        for k in range(N_SIF):
            hit = (x[k] >= trips[k]) if SENSE[k] > 0 else (x[k] <= trips[k])
            if hit and not (bypass >> k) & 1:
                tripbits |= 1 << k; demand[k] += 1
        cs = checksum()
        with lock:
            reg[0] = i & 0xFFFF; reg[1] = (i >> 16) & 0xFFFF; reg[2] = 1; reg[3] = bypass; reg[4] = tripbits
            reg[5:12] = [d & 0xFFFF for d in demand]
            reg[12] = (cs >> 16) & 0xFFFF; reg[13] = cs & 0xFFFF; reg[14] = 1; reg[15] = 0
        exe[i] = time.perf_counter() - ts
    stop.set()
    q.put(dict(jit=jit, exe=exe, peers=stats['peers'], writes=stats['writes'], ev=ev))


def tap_proc(port_in, port_plc, mirror_conn, stop_evt, ready_evt):
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', port_in)); srv.listen(1); ready_evt.set()
    c, _ = srv.accept()
    p = socket.create_connection(('127.0.0.1', port_plc))
    for s in (c, p):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); s.settimeout(0.2)

    def pump(src, dst, direction):
        while not stop_evt.is_set():
            try:
                d = src.recv(4096)
                if not d:
                    break
                dst.sendall(d)
                if mirror_conn is not None:
                    mirror_conn.send((direction, time.time(), d))   # copy only; nothing flows back
            except socket.timeout:
                continue
            except Exception:
                break
    t1 = threading.Thread(target=pump, args=(c, p, 'req'), daemon=True)
    t2 = threading.Thread(target=pump, args=(p, c, 'rsp'), daemon=True)
    t1.start(); t2.start(); stop_evt.wait(); time.sleep(0.3)


def hmi_proc(port, period, stop_evt):
    s = socket.create_connection(('127.0.0.1', port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    tid = 0
    nxt = time.perf_counter()
    while not stop_evt.is_set():
        tid = (tid + 1) & 0xFFFF
        try:
            s.sendall(mbap(tid, struct.pack('>BHH', 4, 0, N_REG))); read_frame(s)
        except Exception:
            break
        nxt += period
        time.sleep(max(0, nxt - time.perf_counter()))


class Detector:
    """Minimal supervisor logic on the decoded status map: bypass state, checksum baseline, coupling."""

    def __init__(self):
        self.base = None; self.ev = {}

    def update(self, regs, t):
        cs = (regs[12] << 16) | regs[13]
        if regs[2] != 1:
            return                                        # PLC not in RUN yet: no baseline
        if self.base is None:
            self.base = cs
        if regs[3] & 1 and 'bypass_seen' not in self.ev:
            self.ev['bypass_seen'] = t
        if cs != self.base and 'drift_seen' not in self.ev:
            self.ev['drift_seen'] = t
            self.ev['coupled'] = bool(regs[3] & 1)       # drift while SIF-01 is bypassed -> coupled condition


def sup_proc(mode, port_plc, mirror_conn, poll_hz, stop_evt, q):
    det = Detector(); sent = 0; n = 0
    if mode == 'mirror':
        buf = b''
        while not stop_evt.is_set():
            if mirror_conn.poll(0.1):
                direction, t, d = mirror_conn.recv()
                if direction != 'rsp':
                    continue
                buf += d
                while len(buf) >= 9:
                    ln = struct.unpack('>H', buf[4:6])[0]
                    if len(buf) < 6 + ln:
                        break
                    pdu = buf[7:6 + ln]; buf = buf[6 + ln:]
                    if pdu[0] == 4 and pdu[1] == 2 * N_REG:
                        det.update(struct.unpack(f'>{N_REG}H', pdu[2:]), t); n += 1
    elif mode == 'poll':
        s = socket.create_connection(('127.0.0.1', port_plc)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tid = 0; nxt = time.perf_counter()
        while not stop_evt.is_set():
            tid = (tid + 1) & 0xFFFF
            f = mbap(tid, struct.pack('>BHH', 4, 0, N_REG))
            try:
                s.sendall(f); sent += len(f)
                _, _, pdu, _ = read_frame(s)
            except Exception:
                break
            det.update(struct.unpack(f'>{N_REG}H', pdu[2:]), time.time()); n += 1
            nxt += 1.0 / poll_hz
            time.sleep(max(0, nxt - time.perf_counter()))
    else:
        stop_evt.wait()
    q.put(dict(ev=det.ev, bytes_to_plc=sent, samples=n))


def one_run(cond, dur, port0):
    mode, hz = cond
    q_plc, q_sup = mp.Queue(), mp.Queue()
    stop, ready, start = mp.Event(), mp.Event(), mp.Event()
    rx, tx = mp.Pipe(duplex=False)                       # one-way: tap -> supervisor
    plc = mp.Process(target=plc_proc, args=(port0, dur, dur * 0.35, dur * 0.6, q_plc, start))
    plc.start(); time.sleep(0.4)
    tap = mp.Process(target=tap_proc, args=(port0 + 1, port0, tx if mode == 'mirror' else None, stop, ready))
    tap.start(); ready.wait()
    hmi = mp.Process(target=hmi_proc, args=(port0 + 1, 0.5, stop)); hmi.start()
    sup = mp.Process(target=sup_proc, args=(mode, port0, rx if mode == 'mirror' else None, hz, stop, q_sup)); sup.start()
    time.sleep(0.5); start.set()
    r = q_plc.get(timeout=dur + 30)
    stop.set()
    s = q_sup.get(timeout=10)
    for p in (plc, tap, hmi, sup):
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    return r, s


if __name__ == '__main__':
    out_dir, dur, reps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    conds = [('off', 0), ('mirror', 0), ('poll', 1), ('poll', 20)]
    names = {('off', 0): 'baseline', ('mirror', 0): 'mirror (passive)', ('poll', 1): 'read-only poll 1 Hz', ('poll', 20): 'read-only poll 20 Hz'}
    rng = np.random.default_rng(7)
    rows, scans = [], []
    port = 15020
    for rep in range(reps):
        for ci in rng.permutation(len(conds)):           # randomised order inside each block
            cond = conds[ci]
            r, s = one_run(cond, dur, port); port += 2
            hmi_peers = len(r['peers'])
            row = dict(condition=names[cond], rep=rep, n_scans=len(r['jit']),
                       jitter_mean_us=r['jit'].mean() * 1e6, jitter_p50_us=np.percentile(r['jit'], 50) * 1e6,
                       jitter_p95_us=np.percentile(r['jit'], 95) * 1e6, jitter_p99_us=np.percentile(r['jit'], 99) * 1e6,
                       jitter_max_us=r['jit'].max() * 1e6, exec_mean_us=r['exe'].mean() * 1e6, exec_p99_us=np.percentile(r['exe'], 99) * 1e6,
                       plc_tcp_peers=hmi_peers, plc_requests_total=sum(p['requests'] for p in r['peers'].values()),
                       plc_write_requests=r['writes'], supervisor_bytes_to_plc=s['bytes_to_plc'], supervisor_samples=s['samples'],
                       bypass_latency_s=(s['ev']['bypass_seen'] - r['ev']['t_bypass']) if 'bypass_seen' in s['ev'] else np.nan,
                       change_latency_s=(s['ev']['drift_seen'] - r['ev']['t_change']) if 'drift_seen' in s['ev'] else np.nan,
                       coupled_flag=s['ev'].get('coupled', ''))
            rows.append(row); print(row, flush=True)
            for i in range(len(r['jit'])):
                scans.append((names[cond], rep, i, r['jit'][i] * 1e6, r['exe'][i] * 1e6))
    with open(os.path.join(out_dir, 'raw_softplc_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    import gzip
    with gzip.open(os.path.join(out_dir, 'raw_softplc_scans.csv.gz'), 'wt', newline='') as f:
        w = csv.writer(f); w.writerow(['condition', 'rep', 'scan', 'jitter_us', 'exec_us']); w.writerows(scans)
