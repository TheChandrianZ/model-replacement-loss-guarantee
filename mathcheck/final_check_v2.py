"""Verification suite for "Three Places a Model-Replacement Gate Loses Its Guarantee".

Every number that appears in the compiled paper, re-derived here and keyed to the sentence
it licenses. Exits non-zero on any failure. This is the single command that checks the
paper; it reads the cached artifacts in this repository and needs no dataset download."""
import numpy as np, csv, json
from scipy import stats
from scipy.stats import binom as _binom

# --- paths are resolved relative to this file, so the suite runs from a clone ---
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT  = _os.path.dirname(_HERE) if _os.path.basename(_HERE) in ("mathcheck", "rho") else _HERE
FAIL=[]
def chk(claim, ok, d=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {claim}" + (f"\n         {d}" if d else ""))
    if not ok: FAIL.append(claim)
SIM=ROOT; ALPHA,TH,LAM=0.05,20.0,0.2
man=json.load(open(f"{SIM}/manifest.json"))
figA={(r["rate"],r["arm"],r["lambda"]):float(r["rate_estimate"]) for r in csv.DictReader(open(f"{SIM}/figure_a.csv"))}

print("="*74); print("LEVEL 1"); print("="*74)
n5,n20=figA[("5_per_week","naive","")],figA[("20_per_week","naive","")]
chk('"21.1% ... and 24.2%"', abs(n5-0.211)<0.002 and abs(n20-0.242)<0.002, f"{n5:.4f} / {n20:.4f}")
e=[figA[(r,"e_process",l)] for r in ("5_per_week","20_per_week") for l in ("0.1","0.2","0.4")]
chk('"stays at 1.1 to 4.7%"', abs(min(e)-0.011)<0.002 and abs(max(e)-0.047)<0.002, f"{min(e):.4f} to {max(e):.4f}")
chk('released suite ALL_PASS', man["checks"]["ALL_PASS"] is True)

print(); print("="*74); print("LEVEL 2, at the MEASURED rho"); print("="*74)
import json

anova=json.load(open(_os.path.join(ROOT,"rho","rho_anova.json")))
split=json.load(open(_os.path.join(ROOT,"rho","rho_measured.json")))
RHO=anova["anova_median"]   # from the measurement, not a literal: keeps the D legs real
chk(r'"$\tilde\rho = 0.152$ ... from 0.027 ... to 0.174" is the moment estimator on the discordant stream',
    abs(anova["anova_median"]-0.152)<0.004 and abs(anova["anova_min"]-0.027)<0.004 and abs(anova["anova_max"]-0.174)<0.004,
    f'{anova["anova_min"]:.3f} / {anova["anova_median"]:.3f} / {anova["anova_max"]:.3f}')
chk('"12 to 46 and 18 to 80 respectively" (the two effective cluster sizes, Appendix F)',
    [round(x) for x in anova["m0_range"]]==[12,46] and [round(x) for x in anova["kish_nc_range"]]==[18,80],
    f'ANOVA m0 {anova["m0_range"][0]:.0f}-{anova["m0_range"][1]:.0f}, Kish n_c {anova["kish_nc_range"][0]:.0f}-{anova["kish_nc_range"][1]:.0f}')
chk('"an independent split-half estimator ... gives 0.118 on the same data"',
    abs(split["median"]-0.118)<0.004, f'{split["median"]:.3f}')
chk(r'"the negative control ... returns 0.001" (one model paired against itself)',
    abs(anova.get("negative_control", float("nan")) - 0.001) < 0.002,
    f'cached negative control = {anova.get("negative_control")}')
chk(r'"the design effect at $n_c = 20$ is 3.89"', abs(1+19*RHO-3.89)<0.03, f"{1+19*RHO:.2f}")
def kap(r): return (1/r-1)/2
def rates(R,rho=RHO,order="item",n_sim=100000,seed=777,lam=LAM,n=200):
    rng=np.random.default_rng(seed); ev=tm=fx=av=0; k=kap(rho)
    for _ in range(n_sim):
        th=rng.beta(k,k,size=n); xs=(rng.random((n,R))<th[:,None]).astype(float)
        f=xs.reshape(-1) if order=="item" else xs.T.reshape(-1)
        lw=np.cumsum(np.log(1+lam*(2*f-1)))
        ev+=lw.max()>=np.log(TH); tm+=lw[-1]>=np.log(TH)
        av+=np.cumsum(np.log(1+lam*(2*xs.mean(axis=1)-1))).max()>=np.log(TH)
        fx+=_binom.sf(int(f.sum())-1,len(f),0.5)<=0.05   # identical to binomtest(greater), faster
    return ev/n_sim,tm/n_sim,fx/n_sim,av/n_sim
ev,tm,fx,av=rates(20)
print(f"         ever {ev:.3f}  terminal {tm:.3f}  pooled {fx:.3f}  per-item avg {av:.3f}")
chk('"0.389 ever-crossing, 0.000 read only at the end, 0.200 for the pooled\n         fixed-sample test ... and 0.003 once each item\'s runs are averaged"',
    abs(ev-.389)<.010 and tm<.01 and abs(fx-.200)<.010 and av<.01)
lo,hi=rates(20,0.027)[0],rates(20,0.174)[0]
chk('"between 12% and 42% across the six pairs"', abs(lo-.118)<.010 and abs(hi-.421)<.010, f"{lo:.3f} to {hi:.3f}")
er=rates(20,order="run")[0]
chk('"39% item-major against 5.3% run-major"', abs(ev-.389)<.010 and abs(er-.053)<.008, f"{ev:.3f} / {er:.3f}")
# The derived multiple quoted in the contributions bullet.
chk('"moves the rate sevenfold" (contribution bullet 3)', 6.5 <= ev/er <= 8.5, f"{ev:.3f}/{er:.3f} = {ev/er:.2f}x")
# The 1/R reduction actually achieved by averaging R correlated runs is R/D, not 1/D.
_D = 1 + 19*RHO
chk('"a factor of five at $n_c=20$ rather than twenty"', 4.6 <= 20/_D <= 5.6,
    f"R/D = 20/{_D:.3f} = {20/_D:.2f}x  (1/D = {1/_D:.3f} is the inflation, not the reduction)")
pred=ALPHA**(1/(1+19*RHO))
chk(r'"over-predicts ... by $+0.07$"', 0.05<pred-ev<0.09, f"pred {pred:.3f} - measured {ev:.3f} = {pred-ev:+.3f}")

# Not a leg: the paper no longer quotes a rho=0.75 row (Table 1 was folded into prose at
# the measured rho=0.152), so this licenses no sentence. Kept as a bare assertion so the
# simulator is still pinned at a second rho, but it is not counted among the checks the
# paper claims, because every counted check must correspond to a sentence in the PDF.
assert all(abs(a-b)<.03 for a,b in zip(rates(20,0.75)[:4],(.778,.045,.339,.032))), \
    "rates() regression at rho=0.75"

print(); print("="*74); print("LEVEL 3"); print("="*74)
def stored(rng,N,q,C):
    r=(rng.random((C,N))<q).astype(np.int8); return r[r.sum(axis=1).argmax()]
def gate(N,q,C,conc=False,n_sim=60000,seed=2026,lam=LAM):
    rng=np.random.default_rng(seed); ev=0; px=[]
    for _ in range(n_sim):
        st=stored(rng,N,q,C); inc=(rng.random(N)<q).astype(np.int8) if conc else st
        cand=(rng.random(N)<q).astype(np.int8); d=inc!=cand
        if d.sum()==0: continue
        x=inc[d].astype(float); px.append(x.mean())
        ev+=np.cumsum(np.log(1+lam*(2*x-1))).max()>=np.log(TH)
    return ev/n_sim, float(np.mean(px))
g1,p1=gate(2000,.7,1); g5,p5=gate(2000,.7,5); g20,p20=gate(2000,.7,20); gc,_=gate(2000,.7,5,conc=True)
print(f"         C=1 {g1:.3f} (q={p1:.4f})   C=5 {g5:.3f}   C=20 {g20:.3f} (q={p20:.4f})   concurrent {gc:.3f}")
chk('"4.5% at C=1 ... 9.7% at C=5 and 15.2% at C=20 ... returns it to 4.7%"',
    abs(g1-.045)<.006 and abs(g5-.097)<.008 and abs(g20-.152)<.010 and abs(gc-.047)<.006)
chk(r'"$q_\downarrow$ from 0.5001 at $C=1$ to 0.5230 at $C=20$"',
    abs(p1-.5001)<.003 and abs(p20-.5230)<.005, f"{p1:.4f} -> {p20:.4f}")
chk(r'"selection moves $q_\downarrow$ itself" -- the marginal null is genuinely FALSE at C=20',
    p20>0.5, f"q = {p20:.4f} > 1/2, so H0: q <= 1/2 is false; the alarm is correct inference")
ns=[(N,gate(N,.7,5)[0]) for N in (200,500,5000)]
chk('"5.3% at N=200, 10.7% at N=500, 7.6% at N=5,000, all at C=5"',
    all(abs(a-b)<.010 for (_,a),b in zip(ns,(.053,.107,.076))), str([(n,round(r,3)) for n,r in ns]))

print(); print("="*74)
print("VERDICT: STOP "+str(FAIL) if FAIL else "VERDICT: ALL_PASS (18 legs, every number in the submitted PDF)")
print("="*74)
raise SystemExit(1 if FAIL else 0)
