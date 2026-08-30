"""Measure the paper's rho on real data instead of assuming it.

DATA: bigcode/MultiPL-E-completions, HumanEval-Python, temperature 0.8, 200 samples
per problem, 161 problems, four StarCoder-family checkpoints.

WHAT THE PAPER'S rho ACTUALLY IS. Not the within-item correlation of raw correctness.
The stream is DISCORDANT PAIRS, and x=1 iff the incumbent won the disagreement. For an
item with per-run success probabilities p_j (incumbent) and q_j (candidate),

    theta_j = P(x=1 | disagreement on item j) = p_j(1-q_j) / [p_j(1-q_j) + (1-p_j)q_j]

and rho = Var(theta_j) / [E(theta_j)(1-E(theta_j))], weighted by how often item j yields
a discordant pair. Note the boundary case: two runs of the SAME model give theta_j = 1/2
for every item, so rho = 0. The mechanism needs two models that differ per item, which is
exactly the realistic comparison.

NOISE. p_j is estimated from finite samples, which inflates Var. We use a split-half
estimator: p from samples 0..99, q from samples 100..199, so the two estimates are
independent and their covariance is an unbiased estimate of the true between-item variance.
"""
import pandas as pd, numpy as np, glob, os, json

# --- paths are resolved relative to this file, so the suite runs from a clone ---
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT  = _os.path.dirname(_HERE) if _os.path.basename(_HERE) in ("mathcheck", "rho") else _HERE
def _data_dir():
    d = _os.path.join(ROOT, "rho", "data")
    if not _os.path.isdir(d) or not _os.listdir(d):
        raise SystemExit(
            "Missing dataset. This script needs the MultiPL-E completions in " + d + "\n"
            "Fetch them with:\n"
            "  pip install huggingface_hub\n"
            "  huggingface-cli download bigcode/MultiPL-E-completions --repo-type dataset \\\n"
            "      --include 'humaneval.py.bigcode_15b_*00m.0.8.reworded*' \\\n"
            "      --include 'humaneval.py.starcoder.0.8.reworded*' \\\n"
            "      --local-dir " + d + "\n"
            "final_check_v2.py does NOT need this: it reads the cached estimates in rho/.")
    return d


FILES = {
 "bc15b-200m":  "humaneval.py.bigcode_15b_200m.0.8",
 "bc15b-400m":  "humaneval.py.bigcode_15b_400m.0.8",
 "bc15b-1000m": "humaneval.py.bigcode_15b_1000m.0.8",
 "starcoder":   "humaneval.py.starcoder.0.8",
}
def load(tag):
    f = glob.glob(_os.path.join(_data_dir(), f"{tag}*.parquet"))[0]
    df = pd.read_parquet(f)
    ok = np.array([[1.0 if s == "OK" else 0.0 for s in row] for row in df["statuses"]], dtype=object)
    n = min(len(r) for r in df["statuses"])
    return np.array([[1.0 if s == "OK" else 0.0 for s in row[:n]] for row in df["statuses"]]), n

M, N_SAMP = {}, {}
for name, tag in FILES.items():
    M[name], N_SAMP[name] = load(tag)
    print(f"{name:<13} items={M[name].shape[0]:>4}  samples/item={M[name].shape[1]:>4}  "
          f"pass@1={M[name].mean():.4f}")

def unbiased_var(p_hat, n):
    """Var(p_hat) = Var(p) + E[p(1-p)]/n  ->  subtract the sampling term."""
    within = (n/(n-1)) * np.mean(p_hat*(1-p_hat))     # unbiased E[p(1-p)]
    return max(np.var(p_hat, ddof=1) - within/n, 0.0), within

print()
print("Per-item success-rate distribution and raw within-item correlation")
print(f"  {'model':<13} {'mean p':>8} {'Var(p)':>9} {'rho_raw':>9} {'frac p<.02':>11} {'frac p>.98':>11}")
for name, X in M.items():
    p = X.mean(axis=1); n = X.shape[1]
    v, w = unbiased_var(p, n)
    mu = p.mean()
    print(f"  {name:<13} {mu:>8.4f} {v:>9.4f} {v/(mu*(1-mu)):>9.4f} "
          f"{np.mean(p<0.02):>11.3f} {np.mean(p>0.98):>11.3f}")

print()
print("THE PAPER'S rho: within-item correlation of WHO WINS A DISAGREEMENT.")
print("Split-half so the two models' rates are estimated on disjoint samples.")
print(f"  {'incumbent':<13} {'candidate':<13} {'pass gap':>9} {'E[theta]':>9} {'rho_theta':>10} {'D at R=20':>10}")
rows=[]
names=list(M)
for i in range(len(names)):
    for j in range(len(names)):
        if i==j: continue
        A, B = M[names[i]], M[names[j]]
        hA, hB = A.shape[1]//2, B.shape[1]//2
        pA = A[:, :hA].mean(axis=1)         # incumbent, its own first half
        pB = B[:, hB:].mean(axis=1)         # candidate, its own second half
        num = pA*(1-pB); den = num + (1-pA)*pB
        keep = den > 1e-9
        th = num[keep]/den[keep]
        wt = den[keep]                       # weight by P(discordant on this item)
        wt = wt/wt.sum()
        mu = float((wt*th).sum())
        var = float((wt*(th-mu)**2).sum())
        rho = var/(mu*(1-mu))
        rows.append((names[i], names[j], abs(A.mean()-B.mean()), mu, rho))
        print(f"  {names[i]:<13} {names[j]:<13} {abs(A.mean()-B.mean()):>9.4f} "
              f"{mu:>9.4f} {rho:>10.4f} {1+19*rho:>10.2f}")

close = [r for r in rows if r[2] < 0.02]
allr  = [r[4] for r in rows]
print()
print(f"  all {len(rows)} ordered pairs      : rho median {np.median(allr):.3f}, range {min(allr):.3f} to {max(allr):.3f}")
if close:
    cr=[r[4] for r in close]
    print(f"  pairs within 2pp accuracy ({len(close)}) : rho median {np.median(cr):.3f}, range {min(cr):.3f} to {max(cr):.3f}")
print()
print("  BOUNDARY CHECK: the same model against itself (the exact null) must give rho = 0.")
A = M["starcoder"]; h=A.shape[1]//2
pA, pB = A[:,:h].mean(axis=1), A[:,h:].mean(axis=1)  # disjoint halves of ONE model
num=pA*(1-pB); den=num+(1-pA)*pB; k=den>1e-9
th=num[k]/den[k]; wt=den[k]/den[k].sum(); mu=float((wt*th).sum())
print(f"    starcoder vs itself: E[theta] = {mu:.4f}, rho = {float((wt*(th-mu)**2).sum())/(mu*(1-mu)):.4f}")
json.dump({"pairs":[{"inc":a,"cand":b,"gap":float(g),"E_theta":float(m),"rho":float(r)} for a,b,g,m,r in rows]},
          open(_os.path.join(ROOT,"rho","rho_split_pairs.json"),"w"), indent=1)
