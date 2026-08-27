"""Cross-check the split-half theta estimate against the standard moment/ANOVA ICC
computed DIRECTLY on the paired discordant stream, which is what the clustered-McNemar
literature (Eliasziw & Donner 1991) actually estimates.

Construction: pair run r of model A with run r of model B on the same item. The pair is
DISCORDANT if the two disagree; x = 1 iff A won it. Cluster = benchmark item, within-
cluster units = that item's discordant runs. Then the one-way ANOVA estimator
    rho = (BMS - WMS) / (BMS + (m0 - 1) WMS)
with m0 the Kish effective cluster size for unequal cluster sizes."""
import pandas as pd, numpy as np, glob, json
FILES={"bc15b-200m":"humaneval.py.bigcode_15b_200m.0.8","bc15b-400m":"humaneval.py.bigcode_15b_400m.0.8",
       "bc15b-1000m":"humaneval.py.bigcode_15b_1000m.0.8","starcoder":"humaneval.py.starcoder.0.8"}
def load(tag):
    df=pd.read_parquet(glob.glob(f"/home/claude/rho/data/{tag}*.parquet")[0])
    n=min(len(r) for r in df["statuses"])
    return np.array([[1.0 if s=="OK" else 0.0 for s in r[:n]] for r in df["statuses"]])
M={k:load(v) for k,v in FILES.items()}

def anova_icc(A,B,rng):
    """one-way random-effects ICC on the discordant stream, unequal cluster sizes"""
    R=min(A.shape[1],B.shape[1])
    a=A[:,:R]; b=B[:,rng.permutation(B.shape[1])[:R]]      # independent pairing of runs
    disc = a!=b
    x, n = [], []
    for j in range(a.shape[0]):
        d=disc[j]
        if d.sum()<2: continue                              # need >=2 units for a within-MS
        x.append(a[j][d]); n.append(int(d.sum()))
    if len(x)<5: return None
    n=np.array(n); K=len(n); N=n.sum()
    grand=np.concatenate(x).mean()
    means=np.array([xi.mean() for xi in x])
    BMS=float((n*(means-grand)**2).sum()/(K-1))
    WMS=float(sum(((xi-mi)**2).sum() for xi,mi in zip(x,means))/(N-K))
    m0=(N-(n**2).sum()/N)/(K-1)   # the ANOVA m0 for unequal clusters. NOT Kish's n_c,
                                  # which is sum(n^2)/sum(n) and is the design-effect quantity.
    rho=(BMS-WMS)/(BMS+(m0-1)*WMS)
    return max(rho,0.0), float(grand), float(m0), K, int(N)

rng=np.random.default_rng(11)
print("Moment/ANOVA ICC on the paired discordant stream (Eliasziw-Donner estimand)")
print(f"  {'pair':<28} {'items':>6} {'disc runs':>10} {'m0':>7} {'E[x]':>7} {'rho_ANOVA':>10}")
names=list(M); vals=[]
for i in range(len(names)):
    for j in range(i+1,len(names)):
        r=anova_icc(M[names[i]],M[names[j]],rng)
        if r is None: continue
        rho,gm,m0,K,N=r; vals.append(rho)
        print(f"  {names[i]+' vs '+names[j]:<28} {K:>6} {N:>10} {m0:>7.1f} {gm:>7.4f} {rho:>10.4f}")
print(f"\n  ANOVA estimator : median {np.median(vals):.3f}, range {min(vals):.3f} to {max(vals):.3f}")
sh=json.load(open("rho_measured.json"))
print(f"  split-half theta: median {sh['median']:.3f}, range {sh['min']:.3f} to {sh['max']:.3f}")
print(f"\n  The two estimators are computed from the same data by different routes.")
print(f"  Agreement to within {abs(np.median(vals)-sh['median']):.3f} is the check that matters.")
print("\n  NEGATIVE CONTROL: one model against itself must give rho = 0.")
for nm in ("starcoder","bc15b-400m"):
    A=M[nm]; h=A.shape[1]//2
    r=anova_icc(A[:,:h],A[:,h:],rng)
    if r: print(f"    {nm:<13} rho_ANOVA = {r[0]:.4f}   E[x] = {r[1]:.4f}")
json.dump({"anova_median":float(np.median(vals)),"anova_min":float(min(vals)),"anova_max":float(max(vals))},
          open("rho_anova.json","w"),indent=1)
