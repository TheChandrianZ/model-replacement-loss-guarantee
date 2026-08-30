"""Figure 1 for the paper. Three panels, one per level, all on the same y axis
(false-alarm rate under the null) now that Level 3 is measured in those units.

Design decisions:
  form   - rate vs parameter, line+marker; the job is magnitude and comparison across arms
  color  - Okabe-Ito subset #0072B2 / #D55E00 / #009E73, checked for contrast in light and dark
  print  - every series carries line style AND marker shape as well as hue, so the figure
           survives grayscale and CVD; identity is never colour-alone
  legend - inside each panel's own axes footer band, never overlapping the data
  grid   - recessive, y only
"""
import numpy as np, csv, json
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
ROOT=_HERE


BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, MUTED = "#1a1a1a", "#6b6b6b"
ALPHA, THRESH, LAM = 0.05, 20.0, 0.2
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,   # TrueType, not Type 3: keeps figure text selectable

    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 6.6,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0, "lines.linewidth": 1.15, "lines.markersize": 3.1,
})

# ---------- Panel A: repeated looks over accumulating data ----------
rows = list(csv.DictReader(open(_os.path.join(ROOT,"naive_running_by_look.csv"))))
looks = [int(r["look_index"]) for r in rows if r["rate"] == "20_per_week"]
naive = [float(r["cumulative_ever_reject_rate"]) for r in rows if r["rate"] == "20_per_week"]
X = np.random.default_rng(12345).binomial(1, 0.5, size=(10000, 1040))
lw = np.cumsum(np.log(1 + LAM*(2*X - 1)), axis=1)
eproc = [float((lw[:, :w*20].max(axis=1) >= np.log(THRESH)).mean()) for w in looks]

# ---------- Panel B: repeated runs, at the MEASURED within-item correlation ----------
import json
RHO, RLO, RHI = 0.152, 0.027, 0.174   # Eliasziw-Donner ICC, moment estimator, six model pairs
def kappa(r): return (1/r - 1)/2
def b_run(R, rho, n_sim=100000, seed=777, n_items=200):
    kap=kappa(rho); rng=np.random.default_rng(seed); ev=it=0
    for _ in range(n_sim):
        th=rng.beta(kap,kap,size=n_items)
        xs=(rng.random((n_items,R))<th[:,None]).astype(float)
        ev+=(np.cumsum(np.log(1+LAM*(2*xs.reshape(-1)-1)))>=np.log(THRESH)).any()
        it+=(np.cumsum(np.log(1+LAM*(2*xs.mean(axis=1)-1)))>=np.log(THRESH)).any()
    return ev/n_sim, it/n_sim
Rs=[1,2,5,10,20]
b_mid=[b_run(R,RHO)[0] for R in Rs]
b_lo =[b_run(R,RLO)[0] for R in Rs]
b_hi =[b_run(R,RHI)[0] for R in Rs]
b_item=[b_run(R,RHO)[1] for R in Rs]
b_pred=[ALPHA**(1.0/(1+(R-1)*RHO)) for R in Rs]

# ---------- Panel C: stored vs concurrently re-measured baseline ----------
def stored_run(rng, N, q, C):
    runs = (rng.random((C, N)) < q).astype(np.int8)
    return runs[runs.sum(axis=1).argmax()]
def gate(N, q, C, concurrent=False, n_sim=60000, seed=2026):
    rng = np.random.default_rng(seed); ever = 0
    for _ in range(n_sim):
        st = stored_run(rng, N, q, C)
        inc = (rng.random(N) < q).astype(np.int8) if concurrent else st
        cand = (rng.random(N) < q).astype(np.int8)
        d = inc != cand
        if d.sum() == 0: continue
        x = inc[d].astype(float)
        ever += np.cumsum(np.log(1 + LAM*(2*x - 1))).max() >= np.log(THRESH)
    return ever/n_sim
Cs = [1, 2, 3, 5, 10, 20]
c_stored = [gate(2000, 0.70, C) for C in Cs]
c_conc   = [gate(2000, 0.70, C, concurrent=True) for C in Cs]

# ---------- draw ----------
fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.42), sharey=True)
def dress(a_, xlab, title, sub):
    a_.axhline(ALPHA, color=MUTED, lw=0.7, ls=(0,(1,2)), zorder=1)
    a_.set_ylim(0, 0.50); a_.set_xlabel(xlab, fontsize=6.4, labelpad=2)
    a_.grid(axis="y", color="#e8e8e6", lw=0.5, zorder=0); a_.set_axisbelow(True)
    for sp in ("top","right"): a_.spines[sp].set_visible(False)
    a_.set_title(title, fontsize=6.9, color=INK, pad=8, loc="left")
    a_.text(0, 1.015, sub, transform=a_.transAxes, fontsize=5.9, color=MUTED, va="bottom")

A = ax[0]
A.plot(looks, naive, color=VERM, ls="-",  marker="o", mfc="white", mew=0.9, markevery=6, label="re-test each look")
A.plot(looks, eproc, color=BLUE, ls="--", marker="s", mfc="white", mew=0.9, markevery=6, label="e-process")
dress(A, "weekly looks", "Level 1: the test", "re-applying a one-look test")
A.set_ylabel("false-alarm rate", fontsize=6.4, labelpad=2)
A.annotate(f"{naive[-1]:.0%}", (looks[-1], naive[-1]), textcoords="offset points",
           xytext=(-3,4), fontsize=6.0, color=VERM, ha="right")

B = ax[1]
B.fill_between(Rs, b_lo, b_hi, color=VERM, alpha=0.15, lw=0)
B.plot(Rs, b_mid,  color=VERM,  ls="-",  marker="o", mfc="white", mew=0.9, label="one entry per run")
B.plot(Rs, b_pred, color=MUTED, ls=(0,(4,2)), marker="", label=r"$\alpha^{1/D}$")
B.plot(Rs, b_item, color=GREEN, ls="-.", marker="^", mfc="white", mew=0.9, label="one entry per item")
dress(B, "discordant entries per item, $n_c$", "Level 2: the evidence stream", "same test, clustered stream")
B.annotate(f"{b_mid[-1]:.0%}", (Rs[-1], b_mid[-1]), textcoords="offset points",
           xytext=(-3,5), fontsize=6.0, color=VERM, ha="right")

C = ax[2]
C.plot(Cs, c_stored, color=VERM,  ls="-",  marker="o", mfc="white", mew=0.9, label="stored baseline")
C.plot(Cs, c_conc,   color=GREEN, ls="-.", marker="^", mfc="white", mew=0.9, label="re-measured baseline")
dress(C, "runs the stored baseline is the best of, $C$", "Level 3: the protocol",
      "same test, selected reference")
A.text(31, ALPHA+0.03, r"$\alpha=0.05$", fontsize=5.9, color=MUTED)

for a_ in ax:
    a_.legend(loc="upper left", ncol=1, frameon=False, fontsize=5.6,
              handlelength=1.9, labelspacing=0.20, handletextpad=0.4,
              borderaxespad=0.15, borderpad=0)
fig.subplots_adjust(left=0.105, right=0.99, top=0.795, bottom=0.235, wspace=0.14)
fig.savefig("figure1.pdf"); fig.savefig("figure1.png", dpi=220)
print("Panel A last:", naive[-1], eproc[-1])
print("Panel B mid:", [round(v,3) for v in b_mid], " band:", [round(v,3) for v in b_lo], "to", [round(v,3) for v in b_hi])
print("Panel B pred:", [round(v,3) for v in b_pred], " (measured rho =", round(RHO,3), ", D at R=20 =", round(1+19*RHO,2), ")")
print("Panel C stored:", [round(v,3) for v in c_stored])
print("Panel C conc  :", [round(v,3) for v in c_conc])
