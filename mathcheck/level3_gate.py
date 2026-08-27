"""LEVEL 3, RE-RUN IN THE SAME UNITS AS LEVELS 1 AND 2.

The council's structural objection: as measured, Level 3 was a bias in a ledger, not a
failure of the gate's guarantee, so 'three places a gate loses its guarantee' was not
what the experiment showed. This puts it in false-alarm-rate units.

Setup. Incumbent and candidate are EXACTLY equivalent: both answer each item correctly
with probability q, independently. The true null holds. But the incumbent's stored run
is not a fresh draw: it is the run that WON a gate, i.e. the best of C runs by measured
score. The gate then compares the candidate's fresh run against those stored answers,
item by item, and bets on the discordant pairs exactly as in Section 3.

Nothing about the test changes. Nothing about the stream's construction changes. Only
the provenance of one side of the comparison changes."""
import numpy as np
from scipy import stats
ALPHA, THRESH, LAM = 0.05, 20.0, 0.2

def stored_run(rng, N, q, C):
    """the incumbent's retained answers: best of C runs by total score (C=1 -> no selection)"""
    runs = (rng.random((C, N)) < q).astype(np.int8)
    return runs[runs.sum(axis=1).argmax()]

def gate_rate(N, q, C, n_sim=4000, lam=LAM, seed=2026):
    rng = np.random.default_rng(seed); ever = 0; px = []
    for _ in range(n_sim):
        inc = stored_run(rng, N, q, C)
        cand = (rng.random(N) < q).astype(np.int8)
        d = inc != cand                       # discordant pairs only
        if d.sum() == 0: continue
        x = inc[d].astype(float)              # 1 iff the stored incumbent was right
        px.append(x.mean())
        ever += np.cumsum(np.log(1 + lam*(2*x - 1))).max() >= np.log(THRESH)
    return ever/n_sim, float(np.mean(px))

print("Selection intensity C = number of runs the stored incumbent won against.")
print("C = 1 is no selection and must reproduce the valid case.\n")
print(f"  {'C':>4} {'P(x=1) on discordant pairs':>28} {'gate ever-fires':>17}")
base = None
for C in (1, 2, 3, 5, 10, 20):
    r, p = gate_rate(2000, 0.70, C)
    if C == 1: base = r
    flag = "   <- valid" if C == 1 else ""
    print(f"  {C:>4} {p:>28.4f} {r:>17.3f}{flag}")

print("\nBenchmark size N, at C = 5:")
print(f"  {'N':>6} {'P(x=1)':>10} {'gate ever-fires':>17}")
for N in (200, 500, 1000, 2000, 5000):
    r, p = gate_rate(N, 0.70, 5)
    print(f"  {N:>6} {p:>10.4f} {r:>17.3f}")

print("\nIncumbent ability q, at C = 5, N = 2000:")
print(f"  {'q':>6} {'P(x=1)':>10} {'gate ever-fires':>17}")
for q in (0.50, 0.60, 0.70, 0.85, 0.95):
    r, p = gate_rate(2000, q, 5)
    print(f"  {q:>6} {p:>10.4f} {r:>17.3f}")

print("\nControl: does the CONCURRENT design restore the guarantee?")
print("(the incumbent is re-measured fresh at gate time, everything else identical)")
def concurrent(N, q, C, n_sim=4000, lam=LAM, seed=2026):
    rng = np.random.default_rng(seed); ever = 0
    for _ in range(n_sim):
        stored_run(rng, N, q, C)                       # selection still happened...
        inc = (rng.random(N) < q).astype(np.int8)      # ...but the gate re-measures
        cand = (rng.random(N) < q).astype(np.int8)
        d = inc != cand
        if d.sum() == 0: continue
        x = inc[d].astype(float)
        ever += np.cumsum(np.log(1 + lam*(2*x-1))).max() >= np.log(THRESH)
    return ever/n_sim
print(f"  stored baseline,     C=5, N=2000: {gate_rate(2000,0.70,5)[0]:.3f}")
print(f"  concurrent baseline, C=5, N=2000: {concurrent(2000,0.70,5):.3f}   (bound {ALPHA})")
