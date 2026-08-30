"""Re-run Level 2 at the MEASURED within-item correlation instead of the assumed one.
rho = 1/(2 kappa + 1)  =>  kappa = (1/rho - 1)/2."""
import numpy as np, json
from scipy import stats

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

ALPHA,TH,LAM,NIT = 0.05,20.0,0.2,200
# The paper's primary rho is the one-way moment (ANOVA) estimator in rho_anova.json.
# rho_measured.json holds the split-half CROSS-CHECK (0.118) and must not be used here.
_a=json.load(open(_os.path.join(ROOT,"rho","rho_anova.json")))
meas={"min":_a["anova_min"],"median":_a["anova_median"],"max":_a["anova_max"]}
def kappa(rho): return (1/rho - 1)/2
def run(R,rho,order="item",n_sim=100000,seed=777,lam=LAM,n_items=NIT):
    kap=kappa(rho); rng=np.random.default_rng(seed); ev=tm=avg=0
    for _ in range(n_sim):
        th=rng.beta(kap,kap,size=n_items)
        xs=(rng.random((n_items,R))<th[:,None]).astype(float)
        f=xs.reshape(-1) if order=="item" else xs.T.reshape(-1)
        lw=np.cumsum(np.log(1+lam*(2*f-1)))
        ev+=lw.max()>=np.log(TH); tm+=lw[-1]>=np.log(TH)
        avg+=np.cumsum(np.log(1+lam*(2*xs.mean(axis=1)-1))).max()>=np.log(TH)
    return ev/n_sim, tm/n_sim, avg/n_sim

print("Level 2 at the measured rho (HumanEval-Python, temp 0.8, 200 samples/problem,")
print("four StarCoder-family checkpoints, noise-corrected).\n")
print(f"  {'rho':>7} {'source':<26} {'D at R=20':>10} {'alpha^(1/D)':>12} {'ever-cross':>11} {'terminal':>9} {'per-item avg':>13}")
for rho,label in [(meas["min"],"closest-matched pair"),(meas["median"],"median over 6 pairs"),
                  (meas["max"],"widest-apart pair")]:
    D=1+19*rho; e,t,a=run(20,rho)
    print(f"  {rho:>7.3f} {label:<26} {D:>10.2f} {ALPHA**(1/D):>12.3f} {e:>11.3f} {t:>9.3f} {a:>13.3f}")

RHO=meas["median"]
print(f"\nR sweep at the measured median rho = {RHO:.3f}:")
print(f"  {'R':>4} {'ever-cross':>11} {'alpha^(1/D)':>12}")
for R in (1,2,5,10,20):
    e,_,_=run(R,RHO); D=1+(R-1)*RHO
    print(f"  {R:>4} {e:>11.3f} {ALPHA**(1/D):>12.3f}")
print(f"\nOrdering at rho = {RHO:.3f}:  item-major {run(20,RHO,'item')[0]:.3f}   run-major {run(20,RHO,'run')[0]:.3f}")
print(f"Kubler's pooled fixed-sample test at rho = {RHO:.3f}:", end=" ")
rng=np.random.default_rng(777); fx=0
for _ in range(4000):
    th=rng.beta(kappa(RHO),kappa(RHO),size=NIT)
    f=(rng.random((NIT,20))<th[:,None]).astype(float).reshape(-1)
    fx+=stats.binomtest(int(f.sum()),len(f),0.5,alternative="greater").pvalue<=0.05
print(f"{fx/4000:.3f}")
