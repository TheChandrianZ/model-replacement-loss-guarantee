"""NEW IDEA, tested before anyone is asked to search for it.

Under the VALID null the log-factor has drift mu = (1/2)log(1-lam^2) and variance
sigma^2 = (1/4)log^2((1+lam)/(1-lam)).  For Brownian motion with negative drift,
P(sup >= L) = exp(-2|mu|L/sigma^2).  At L = log(1/alpha) that exponent is ~1, so the
Brownian approximation REPRODUCES Ville.  Clustering leaves mu alone and multiplies
sigma^2 by the design effect D.  Prediction:

        P(gate ever fires)  ~=  alpha ** (1/D),        D = 1 + (R-1)*rho

If that tracks the measurements across lambda, R and spread, the paper gets a formula
instead of a table."""
import numpy as np
from scipy import stats
ALPHA, THRESH = 0.05, 20.0

def mu_sigma(lam):
    mu  = 0.5*np.log(1-lam**2)
    s2  = 0.25*np.log((1+lam)/(1-lam))**2
    return mu, s2

print("Sanity: does the Brownian exponent reproduce Ville on a VALID stream?")
for lam in (0.05,0.1,0.2,0.4,0.6,0.8):
    mu,s2 = mu_sigma(lam)
    print(f"   lam={lam:<5} 2|mu|/sigma^2 = {2*abs(mu)/s2:.4f}   (Ville needs exactly 1)")

def design_effect(R, conc, lam, n=400000, seed=5):
    rng=np.random.default_rng(seed)
    th=rng.beta(1/conc,1/conc,size=n)
    ls=np.log(1+lam*(2*(rng.random((n,R))<th[:,None])-1))
    _,s2 = mu_sigma(lam)
    return float(ls.sum(axis=1).var()/(R*s2))

def measured(n_items,R,lam,conc,n_sim=4000,seed=4242):
    rng=np.random.default_rng(seed); ev=0
    for _ in range(n_sim):
        th=rng.beta(1/conc,1/conc,size=n_items)
        x=(rng.random((n_items,R))<th[:,None]).astype(float).reshape(-1)
        ev += np.cumsum(np.log(1+lam*(2*x-1))).max() >= np.log(THRESH)
    return ev/n_sim

print()
print(f"  {'lam':>5} {'R':>4} {'conc':>6} {'D':>7} {'alpha^(1/D)':>12} {'measured':>10} {'err':>7}")
errs=[]
for lam,R,conc in [(0.2,20,6.0),(0.2,10,6.0),(0.2,5,6.0),(0.2,2,6.0),
                   (0.1,20,6.0),(0.4,20,6.0),(0.05,20,6.0),
                   (0.2,20,0.25),(0.2,20,1.0),(0.2,20,3.0),(0.2,20,20.0),
                   (0.4,10,1.0),(0.1,5,3.0)]:
    D  = design_effect(R,conc,lam)
    pr = ALPHA**(1/D)
    m  = measured(600,R,lam,conc,n_sim=1500)
    errs.append(abs(pr-m))
    print(f"  {lam:>5} {R:>4} {conc:>6} {D:>7.2f} {pr:>12.3f} {m:>10.3f} {pr-m:>+7.3f}")
print()
print(f"  mean |error| {np.mean(errs):.3f}   max |error| {np.max(errs):.3f}")
print("  (Brownian ignores jump overshoot, so it should OVER-predict; check the sign is consistent)")
