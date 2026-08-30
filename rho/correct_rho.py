"""The same-model-against-itself case must give rho = 0 exactly. Whatever it returns is
the estimation-noise floor of this estimator at this sample size. Measure it for all four
models, subtract, and report the corrected rho with the correction stated."""
import pandas as pd, numpy as np, glob, json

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

FILES={"bc15b-200m":"humaneval.py.bigcode_15b_200m.0.8","bc15b-400m":"humaneval.py.bigcode_15b_400m.0.8",
       "bc15b-1000m":"humaneval.py.bigcode_15b_1000m.0.8","starcoder":"humaneval.py.starcoder.0.8"}
def load(tag):
    df=pd.read_parquet(glob.glob(_os.path.join(_data_dir(), f"{tag}*.parquet"))[0])
    n=min(len(r) for r in df["statuses"])
    return np.array([[1.0 if s=="OK" else 0.0 for s in r[:n]] for r in df["statuses"]])
M={k:load(v) for k,v in FILES.items()}

def rho_theta(pA,pB):
    num=pA*(1-pB); den=num+(1-pA)*pB; k=den>1e-9
    th=num[k]/den[k]; wt=den[k]/den[k].sum(); mu=float((wt*th).sum())
    return mu, float((wt*(th-mu)**2).sum())/(mu*(1-mu))

print("NOISE FLOOR: one model split into disjoint halves. True rho is 0 by construction.")
floors=[]
for name,X in M.items():
    h=X.shape[1]//2
    mu,r=rho_theta(X[:,:h].mean(axis=1), X[:,h:].mean(axis=1))
    floors.append(r); print(f"  {name:<13} n/half={h:>3}  E[theta]={mu:.4f}  rho={r:.4f}  (should be 0)")
floor=float(np.median(floors))
print(f"  median noise floor: {floor:.4f}\n")

print("CORRECTED rho for real model pairs:")
print(f"  {'pair':<28} {'gap':>7} {'E[theta]':>9} {'raw':>7} {'corrected':>10} {'D@R=20':>8}")
names=list(M); out=[]
for i in range(len(names)):
    for j in range(i+1,len(names)):
        A,B=M[names[i]],M[names[j]]
        hA,hB=A.shape[1]//2,B.shape[1]//2
        mu,r=rho_theta(A[:,:hA].mean(axis=1), B[:,hB:].mean(axis=1))
        c=max(r-floor,0.0); gap=abs(A.mean()-B.mean())
        out.append((f"{names[i]} vs {names[j]}",gap,mu,r,c))
        print(f"  {names[i]+' vs '+names[j]:<28} {gap:>7.3f} {mu:>9.4f} {r:>7.4f} {c:>10.4f} {1+19*c:>8.2f}")
cs=[o[4] for o in out]
print(f"\n  corrected rho: median {np.median(cs):.3f}, range {min(cs):.3f} to {max(cs):.3f}")
best=min(out,key=lambda o:o[1])
print(f"  closest-matched pair ({best[0]}, gap {best[1]:.3f}): rho = {best[4]:.3f}, D = {1+19*best[4]:.2f}")
print(f"  measured median rho = {np.median(cs):.3f} implies D = {1+19*np.median(cs):.2f}")
json.dump({"floor":floor,"median":float(np.median(cs)),"min":float(min(cs)),"max":float(max(cs)),
           "pairs":[{"pair":a,"gap":b,"E_theta":c,"rho_raw":d,"rho_corrected":e} for a,b,c,d,e in out]},
          open(_os.path.join(ROOT,"rho","rho_measured.json"),"w"),indent=1)
