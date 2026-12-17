"""Replay the Secu_Comp CPA and record, per key byte, the best guess and the
rank of the true byte as the number of traces grows.

Same method as dec.m / analyse.m: last-round Hamming-distance model,
attack window 3069:3268 (MATLAB indexing), score = sum of the squares of the
five largest |Pearson correlations| in the window.

Usage: cpa.py <data_dir> <out.json> [step]
"""
import json
import sys

import h5py
import numpy as np
from scipy.io import loadmat

data_dir, out_path = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 250

WIN = slice(3068, 3268)  # MATLAB 3069:3268
SHIFTROW = np.array([1, 6, 11, 16, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12]) - 1


def aes_sbox():
    """Standard AES S-box, generated rather than copied."""
    sbox = [0] * 256
    p = q = 1
    while True:
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)  # p *= 3
        q ^= q << 1  # q /= 3
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q ^ ((q << 1 | q >> 7) & 0xFF) ^ ((q << 2 | q >> 6) & 0xFF)
        x ^= ((q << 3 | q >> 5) & 0xFF) ^ ((q << 4 | q >> 4) & 0xFF)
        sbox[p] = x ^ 0x63
        if p == 1:
            break
    sbox[0] = 0x63
    return np.array(sbox, dtype=np.uint8)


SBOX = aes_sbox()
INV_SBOX = np.zeros(256, dtype=np.uint8)
INV_SBOX[SBOX] = np.arange(256, dtype=np.uint8)
HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.float64)

assert SBOX[0x53] == 0xED and INV_SBOX[0xED] == 0x53  # FIPS-197 example


def last_round_key(key):
    """AES-128 key schedule: master key (16 bytes) -> round key 10."""
    w = [list(key[4 * i : 4 * i + 4]) for i in range(4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = [int(SBOX[b]) for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = ((rcon << 1) ^ 0x1B) & 0xFF if rcon & 0x80 else rcon << 1
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return [b for word in w[40:44] for b in word]


cto = loadmat(f"{data_dir}/cto_dec.mat")["cto_dec"].astype(np.uint8)
key = loadmat(f"{data_dir}/key_dec.mat")["key_dec"].astype(np.uint8)
assert (key == key[0]).all(), "key is expected to be constant across traces"
master = [int(b) for b in key[0]]
k10 = last_round_key(master)

with h5py.File(f"{data_dir}/L.mat", "r") as f:
    d = f["L"]
    # MATLAB v7.3 stores arrays column-major: (Ns, Ntraces) on disk.
    if d.shape[0] < d.shape[1]:
        traces = d[WIN, :].T
        n_samples = d.shape[0]
    else:
        traces = d[:, WIN]
        n_samples = d.shape[1]
traces = np.ascontiguousarray(traces, dtype=np.float64)
n_traces, width = traces.shape
assert cto.shape == (n_traces, 16), (cto.shape, traces.shape)

steps = list(range(step, n_traces + 1, step))
guesses = np.zeros((16, len(steps)), dtype=int)
ranks = np.zeros((16, len(steps)), dtype=int)
hyp = np.arange(256, dtype=np.uint8)

for b in range(16):
    z = INV_SBOX[cto[:, b][:, None] ^ hyp[None, :]]
    h = HW[z ^ cto[:, SHIFTROW[b]][:, None]]  # (n_traces, 256)
    sh = np.zeros(256)
    shh = np.zeros(256)
    st = np.zeros(width)
    stt = np.zeros(width)
    sht = np.zeros((256, width))
    start = 0
    for s, n in enumerate(steps):
        hc, tc = h[start:n], traces[start:n]
        sh += hc.sum(0)
        shh += (hc * hc).sum(0)
        st += tc.sum(0)
        stt += (tc * tc).sum(0)
        sht += hc.T @ tc
        start = n
        cov = n * sht - np.outer(sh, st)
        var = np.outer(n * shh - sh**2, n * stt - st**2)
        corr = np.abs(cov / np.sqrt(var))
        score = (np.sort(corr, axis=1)[:, -5:] ** 2).sum(1)
        guesses[b, s] = int(score.argmax())
        ranks[b, s] = int((score > score[k10[b]]).sum()) + 1

json.dump(
    {
        "n_traces": n_traces,
        "n_samples": n_samples,
        "window": [WIN.start + 1, WIN.stop],
        "step": step,
        "steps": steps,
        "master_key": master,
        "k10": k10,
        "guesses": guesses.tolist(),
        "ranks": ranks.tolist(),
    },
    open(out_path, "w"),
)

ge = ranks.mean(0)
first_all = next((n for n, g in zip(steps, ge) if g == 1), None)
stable = next(
    (steps[i] for i in range(len(steps)) if (ranks[:, i:] == 1).all()), None
)
print(f"traces={n_traces} samples={n_samples} window={WIN.start + 1}:{WIN.stop}")
print(f"final guess == K10: {(guesses[:, -1] == np.array(k10)).sum()}/16")
print(f"first step with GE=1: {first_all}; GE=1 from then on: {stable}")
for n in (1000, 2000, 4000, 6000, 8000, 10000, 20000):
    if n in steps:
        i = steps.index(n)
        print(f"  {n:>6} traces: GE={ge[i]:.2f}, bytes correct={(ranks[:, i] == 1).sum()}/16")
lock = [
    next(steps[i] for i in range(len(steps)) if (ranks[b, i:] == 1).all())
    for b in range(16)
]
print("per-byte lock-in (traces):", lock)
