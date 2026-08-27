"""Stress test the claim 'the terminal e-value keeps its level'.
Worry: at N=200 items the negative drift (N*R*0.5*log(1-lam^2)) has 4000 entries to
accumulate over, which may be the only reason the endpoint looks fine. If so the claim
is an artifact of one configuration and must not go in the paper as stated."""
import numpy as np
from scipy import stats
LAM, THRESH, CONC = 0.2, 20.0, 6.0

def rates(n_items, R, lam=LAM, conc=CONC, n_sim=4000, seed=4242):
    rng=np.random.default_rng(seed); ev=tm=0
    for _ in range(n_sim):
        th=rng.beta(1/conc,1/conc,size=n_items)
        x=(rng.random((n_items,R))<th[:,None]).astype(float).reshape(-1)
        lw=np.cumsum(np.log(1+lam*(2*x-1)))
        ev+=lw.max()>=np.log(THRESH); tm+=lw[-1]>=np.log(THRESH)
    return ev/n_sim, tm/n_sim

def gaussian_pred(n_items,R,lam=LAM,conc=CONC):
    drift = n_items*R*0.5*np.log(1-lam**2)
    rng=np.random.default_rng(1); th=rng.beta(1/conc,1/conc,size=400000)
    blk=np.log(1+lam*(2*(rng.random((400000,R))<th[:,None])-1)).sum(axis=1)
    sd=blk.std()*np.sqrt(n_items)
    return 1-stats.norm.cdf((np.log(THRESH)-drift)/sd)

print("Sweep 1: number of items, at R=20.  Does the endpoint claim survive small N?")
print(f"  {'items':>6} {'entries':>8} {'ever-cross':>11} {'TERMINAL':>10} {'gauss pred':>11}")
for n in (5,10,20,50,100,200,400):
    e,t = rates(n,20); g = gaussian_pred(n,20)
    flag = "   <-- terminal BREAKS" if t > 0.05 else ""
    print(f"  {n:>6} {n*20:>8} {e:>11.3f} {t:>10.3f} {g:>11.3f}{flag}")

print()
print("Sweep 2: bet size, at 200 items x R=20.")
print(f"  {'lambda':>7} {'ever-cross':>11} {'TERMINAL':>10}")
for lam in (0.05,0.1,0.2,0.4,0.6):
    e,t = rates(200,20,lam=lam); print(f"  {lam:>7} {e:>11.3f} {t:>10.3f}" + ("   <-- terminal BREAKS" if t>0.05 else ""))

print()
print("Sweep 3: runs per item, at 200 items.")
print(f"  {'R':>4} {'ever-cross':>11} {'TERMINAL':>10}")
for R in (2,5,10,20,50):
    e,t = rates(200,R); print(f"  {R:>4} {e:>11.3f} {t:>10.3f}" + ("   <-- terminal BREAKS" if t>0.05 else ""))
