"""
Experiment A: false-alarm inflation under the null.
Naive repeated exact one-sided McNemar (binomial) vs the betting e-process.

Built to spec in claude/three-day-plan.md PART 1 (this is the CURRENT, superseding
spec -- claude/sim-spec-hybrid.md Experiments B and C are cut). No dependency on
the confseq library: lambda is a fixed, explicit, predictable constant, so the
wealth process is just a running product, implemented directly.

Run: python3 experiment_a.py
Everything is seeded and deterministic; re-running reproduces identical output
(checked explicitly by V8 below).
"""
import json
import os
import time
import numpy as np
from scipy import stats

# OUT_DIR repointed 25 Aug (mixture build session): was the absolute path of the
# original sandbox ("/home/claude/sim"); now the script's own directory, so the
# artifact runs anywhere. Environmental change only -- disclosed in disclosure.md.
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED = 12345
ALPHA = 0.05
THRESHOLD = 1.0 / ALPHA  # 20
LAMBDAS = [0.1, 0.2, 0.4]
# --- Mixture arm (added 25 Aug per sim-spec-mixture.md; pre-registered, NOT adjustable) ---
# Uniform average over the SAME fixed grid. Weights are fixed here at module level,
# BEFORE any stream is generated (V9 structural requirement). Never a max over
# lambda; never weights chosen after seeing which component is winning.
MIX_LAMBDAS = (0.1, 0.2, 0.4)
MIX_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
assert abs(sum(MIX_WEIGHTS) - 1.0) < 1e-12, "mixture weights must sum to 1"
assert tuple(LAMBDAS) == MIX_LAMBDAS, "mixture grid must be the already-verified lambda grid"
# Numerical guard only, NOT a statistical choice (disclosed in disclosure.md):
# component log-wealth is clipped at log(1e12) before exponentiating. The clip sits
# ~10 orders of magnitude ABOVE the alarm threshold (20), so no threshold crossing
# can be created or destroyed by it.
LOGW_CLIP = float(np.log(1e12))
RATES = {"5_per_week": 5, "20_per_week": 20}
WEEKS = 52
N_SIM = 10000
THETA_NULL = 0.5

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


# ---------------------------------------------------------------------------
# Core generators
# ---------------------------------------------------------------------------

def simulate_streams(n_sim, T, theta, seed):
    """x_i = 1 iff the new model lost pair i (the degradation direction)."""
    rng = np.random.default_rng(seed)
    return rng.binomial(1, theta, size=(n_sim, T))


def naive_critical_values(look_schedule, alpha):
    """For each look size k, smallest s in [0,k] with P(Binom(k,0.5) >= s) <= alpha.
    One-sided exact test, matching Kubler et al.'s exact one-sided McNemar."""
    crit = {}
    for k in look_schedule:
        s = 0
        while s <= k and stats.binom.sf(s - 1, k, 0.5) > alpha:
            s += 1
        crit[k] = s  # s > k means "never rejects at this k" (can't happen for reasonable alpha,k)
    return crit


def naive_ever_reject(X, look_schedule, alpha):
    n_sim, T = X.shape
    cum = np.cumsum(X, axis=1)  # cum[:, k-1] = successes in first k pairs
    crit = naive_critical_values(look_schedule, alpha)
    ever = np.zeros(n_sim, dtype=bool)
    per_look_rate = []
    for k in look_schedule:
        s_k = cum[:, k - 1]
        reject_here = s_k >= crit[k]
        ever |= reject_here
        per_look_rate.append(ever.mean())  # running (cumulative-looks) ever-reject rate
    return ever, per_look_rate, crit


def eprocess_log_wealth(X, lam):
    """log W_t for constant, predictable lambda (a constant trivially depends
    only on x[:i], never on x[i:] -- see V5)."""
    factor = 1.0 + lam * (2 * X.astype(np.float64) - 1.0)  # (1+lam) or (1-lam)
    return np.cumsum(np.log(factor), axis=1)


def eprocess_ever_cross(log_wealth, threshold):
    return (log_wealth >= np.log(threshold)).any(axis=1)


def mixture_wealth(X):
    """W_t^mix = sum_k MIX_WEIGHTS[k] * W_t^(MIX_LAMBDAS[k]), all on the SAME stream.

    Validity, by hand (V3-mix analytic leg): each W^(lambda) is a nonnegative
    supermartingale under H0 -- its per-step factor has conditional expectation
    1 + lambda*(2*theta - 1) <= 1 for theta <= 1/2, and exactly 1 at theta = 1/2.
    Expectation is linear, so with weights fixed in advance,
        E[W_t^mix | past] = sum_k w_k E[W_t^(k) | past] <= W_{t-1}^mix,
    and E[W_t^mix] = sum_k w_k * 1 = 1 exactly at theta = 1/2. A nonnegative
    supermartingale starting at 1, so Ville applies unchanged:
    P(sup_t W_t^mix >= 20) <= 0.05.

    Note (spec section 2): W^mix is NOT itself a product process -- there is no
    single per-step factor to check -- so V3-mix operates on W^mix directly.
    All components run on the same stream from index 1 (mixing processes started
    at different times would be a second route to the optional-starting abuse).
    """
    W = np.zeros(X.shape, dtype=np.float64)
    for w, lam in zip(MIX_WEIGHTS, MIX_LAMBDAS):
        W += w * np.exp(np.minimum(eprocess_log_wealth(X, lam), LOGW_CLIP))
    return W


# ---------------------------------------------------------------------------
# Run Experiment A for both rates
# ---------------------------------------------------------------------------

results = {}
manifest = {
    "seed": SEED,
    "alpha": ALPHA,
    "threshold_1_over_alpha": THRESHOLD,
    "lambdas": LAMBDAS,
    "n_sim": N_SIM,
    "theta_null": THETA_NULL,
    "weeks": WEEKS,
    "rates_per_week": RATES,
    "numpy_version": np.__version__,
    "scipy_version": stats.__name__ and __import__("scipy").__version__,
    "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}

for rate_name, rate in RATES.items():
    T = rate * WEEKS
    look_schedule = [rate * w for w in range(1, WEEKS + 1)]
    X = simulate_streams(N_SIM, T, THETA_NULL, seed=SEED)

    ever_naive, naive_running, crit = naive_ever_reject(X, look_schedule, ALPHA)
    naive_rate = ever_naive.mean()
    naive_se = np.sqrt(naive_rate * (1 - naive_rate) / N_SIM)

    e_results = {}
    for lam in LAMBDAS:
        logW = eprocess_log_wealth(X, lam)
        ever_e = eprocess_ever_cross(logW, THRESHOLD)
        rate_e = ever_e.mean()
        se_e = np.sqrt(rate_e * (1 - rate_e) / N_SIM)
        # flatness check: ever-cross rate at intermediate horizons (V7, e-arm)
        checkpoints = sorted(set([T // 4, T // 2, (3 * T) // 4, T]))
        flat_trace = []
        for cp in checkpoints:
            r = (logW[:, :cp].max(axis=1) >= np.log(THRESHOLD)).mean()
            flat_trace.append((cp, round(float(r), 4)))
        e_results[lam] = {
            "ever_cross_rate": rate_e,
            "mc_se": se_e,
            "flat_trace": flat_trace,
        }

    # Mixture arm, on the SAME streams (identical X) as the naive and fixed-lambda arms.
    W_mix = mixture_wealth(X)
    ever_mix = (W_mix >= THRESHOLD).any(axis=1)
    rate_mix = float(ever_mix.mean())
    se_mix = float(np.sqrt(rate_mix * (1 - rate_mix) / N_SIM))
    mix_checkpoints = sorted(set([T // 4, T // 2, (3 * T) // 4, T]))
    mix_flat = []
    for cp in mix_checkpoints:
        mix_flat.append((cp, round(float((W_mix[:, :cp].max(axis=1) >= THRESHOLD).mean()), 4)))
    mixture_summary = {
        "ever_cross_rate": rate_mix,
        "mc_se": se_mix,
        "flat_trace": mix_flat,
    }
    del W_mix  # transient; recomputed from X where later checks need the trajectory

    results[rate_name] = {
        "T": T,
        "naive_ever_reject_rate": naive_rate,
        "naive_mc_se": naive_se,
        "naive_running_by_look": naive_running,
        "e_arm": e_results,
        "mixture": mixture_summary,
        "X": X,  # kept in-memory only, not serialized
    }

# ---------------------------------------------------------------------------
# V1 -- naive arm at K = 1 look (single look at n = T, no schedule)
# ---------------------------------------------------------------------------
log("=" * 78)
log("V1  Naive arm at K = 1 look")
log("Pass condition: empirical rejection rate approx alpha = 0.05, within MC error")
v1_summary = []
for rate_name, rate in RATES.items():
    T = results[rate_name]["T"]
    X = results[rate_name]["X"]
    crit = naive_critical_values([T], ALPHA)
    s_T = X.sum(axis=1)
    reject = s_T >= crit[T]
    rate_hat = reject.mean()
    se = np.sqrt(rate_hat * (1 - rate_hat) / N_SIM)
    realized_level = stats.binom.sf(crit[T] - 1, T, 0.5)
    log(f"  n={T:5d}  emp. rejection rate = {rate_hat:.4f} +/- {se:.4f}   "
        f"(exact realized level at this n = {realized_level:.4f}, conservative by discreteness)")
    v1_pass = rate_hat <= ALPHA + 3 * se  # conservative-by-discreteness, so <= not approx=
    v1_summary.append(v1_pass)
    log(f"  -> {'PASS' if v1_pass else 'FAIL'} (<= alpha within MC error; exact tests are conservative, not anti-conservative)")
V1_PASS = all(v1_summary)
log(f"V1 overall: {'PASS' if V1_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V2 -- e-arm ever-crossing rate, at every K
# ---------------------------------------------------------------------------
log("=" * 78)
log("V2  e-arm ever-crossing rate (Ville)")
log("Pass condition: P(sup_t W_t >= 20) <= 0.05 within MC error, at every K")
v2_summary = []
for rate_name in RATES:
    T = results[rate_name]["T"]
    for lam in LAMBDAS:
        er = results[rate_name]["e_arm"][lam]
        rate_e, se_e = er["ever_cross_rate"], er["mc_se"]
        v2_pass = rate_e <= ALPHA + 3 * se_e
        v2_summary.append(v2_pass)
        log(f"  {rate_name:12s} lambda={lam:.1f}  ever-cross rate = {rate_e:.4f} +/- {se_e:.4f}  "
            f"-> {'PASS' if v2_pass else 'FAIL'} (Ville bound: <= {ALPHA})")
        log(f"      flatness trace (cum. horizon -> rate): {er['flat_trace']}")
V2_PASS = all(v2_summary)
log(f"V2 overall: {'PASS' if V2_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V2-mix -- mixture ever-crossing rate (Ville), added 25 Aug (sim-spec-mixture.md)
# ---------------------------------------------------------------------------
log("=" * 78)
log("V2-mix  Mixture ever-crossing rate (Ville)")
log("Pass condition: P(sup_t W_t^mix >= 20) <= 0.05 within MC error (3 SE), both panels")
log("Note (spec section 10.2): a passing V2-mix is NOT proof by itself -- the review")
log("exhibited bug classes whose true crossing rate hides inside the MC tolerance. The")
log("structural guards (V5, V9) plus V10 carry the real weight; this check reports the")
log("measured rate the arm exists to support. Sanity expectation (not a pass condition):")
log("the rate should land in the neighbourhood of its components' (roughly 1% to 5%).")
v2mix_summary = []
for rate_name in RATES:
    mx = results[rate_name]["mixture"]
    ok = mx["ever_cross_rate"] <= ALPHA + 3 * mx["mc_se"]
    v2mix_summary.append(ok)
    log(f"  {rate_name:12s} mix(0.1,0.2,0.4)  ever-cross rate = {mx['ever_cross_rate']:.4f} "
        f"+/- {mx['mc_se']:.4f}  -> {'PASS' if ok else 'FAIL'} (Ville bound: <= {ALPHA})")
    log(f"      flatness trace (cum. horizon -> rate): {mx['flat_trace']}")
V2MIX_PASS = all(v2mix_summary)
log(f"V2-mix overall: {'PASS' if V2MIX_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V3 -- per-step factor expectation + no upward drift
# ---------------------------------------------------------------------------
log("=" * 78)
log("V3  Per-step factor expectation + no upward drift")
log("(a) analytic: E[1 + lambda(2x-1)] at theta=1/2, checked by hand")
v3a_pass = True
for lam in LAMBDAS:
    e_factor = 1 + lam * (2 * THETA_NULL - 1)
    ok = abs(e_factor - 1.0) < 1e-12
    v3a_pass &= ok
    log(f"    lambda={lam:.1f}: E[factor] = 1 + {lam}*(2*0.5-1) = {e_factor:.6f}  -> {'PASS' if ok else 'FAIL'}")

log("(b) sample mean W_t approx 1 at SMALL t (not large t -- see note in three-day-plan.md 1.4)")
v3b_pass = True
for rate_name in RATES:
    X = results[rate_name]["X"]
    for lam in LAMBDAS:
        logW = eprocess_log_wealth(X, lam)
        for t_small in [1, 5, 20, 50]:
            if t_small > logW.shape[1]:
                continue
            mean_w = np.exp(logW[:, t_small - 1]).mean()
            ok = abs(mean_w - 1.0) < 0.15  # loose band; small-t sample mean is noisy but should hover near 1
            if t_small in (1, 5) and lam <= 0.2:
                v3b_pass &= ok
        log(f"    {rate_name:12s} lambda={lam:.1f}: mean W_t at t=1,5,20,50 = "
            f"{[round(float(np.exp(logW[:, t-1]).mean()),4) for t in [1,5,20,50] if t <= logW.shape[1]]}")

log("(c) no upward drift anywhere: sample mean must not be PERSISTENTLY > 1 as t grows")
v3c_pass = True
for rate_name in RATES:
    X = results[rate_name]["X"]
    T = results[rate_name]["T"]
    for lam in LAMBDAS:
        logW = eprocess_log_wealth(X, lam)
        checkpoints = [T // 8, T // 4, T // 2, (3 * T) // 4, T]
        means = [float(np.exp(logW[:, cp - 1]).mean()) for cp in checkpoints if cp >= 1]
        # "drift up" signature: means increasing and staying persistently > ~1.2 at large t
        persistent_up = all(m > 1.2 for m in means[-2:]) if len(means) >= 2 else False
        v3c_pass &= not persistent_up
        log(f"    {rate_name:12s} lambda={lam:.1f}: mean W_t at checkpoints {checkpoints} = "
            f"{[round(m,4) for m in means]}  -> {'PASS (decaying/bounded, expected under right-skew)' if not persistent_up else 'FAIL (upward drift)'}")

V3_PASS = v3a_pass and v3b_pass and v3c_pass
log(f"V3 overall: {'PASS' if V3_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V3-mix -- martingale property of the mixture (added 25 Aug, sim-spec-mixture.md)
# Operates on W^mix DIRECTLY: the mixture is not a product process, so there is
# no per-step factor to check (spec section 2, correctness point (a)).
# ---------------------------------------------------------------------------
log("=" * 78)
log("V3-mix  Martingale property of the mixture (checked on W^mix directly)")
log("(a) analytic, by hand: E[W_t^mix] = sum_k w_k E[W_t^(k)] = sum_k w_k * 1 = 1 at")
log("    theta = 1/2, by linearity of expectation from the components (each component's")
log("    E[W_t^(k)] = 1 is V3(a) above; full derivation in mixture_wealth() docstring).")
v3mix_a = abs(sum(MIX_WEIGHTS) - 1.0) < 1e-12  # weights sum to 1 => E[W_mix] = 1 by linearity
log(f"    weights sum to {sum(MIX_WEIGHTS):.12f} -> E[W_t^mix] = 1 exactly -> {'PASS' if v3mix_a else 'FAIL'}")

log("(b) empirical: sample mean of W_t^mix approx 1 at small t (t <= 50; band 0.15, the")
log("    same band V3(b) uses for the components -- averaging can only reduce the skew)")
v3mix_b = True
for rate_name in RATES:
    X = results[rate_name]["X"]
    W_mix = mixture_wealth(X)
    small_ts = [t for t in [1, 5, 20, 50] if t <= W_mix.shape[1]]
    means_small = [float(W_mix[:, t - 1].mean()) for t in small_ts]
    for m in means_small:
        v3mix_b &= abs(m - 1.0) < 0.15
    log(f"    {rate_name:12s} mix: mean W_t^mix at t={small_ts} = {[round(m, 4) for m in means_small]}")
    del W_mix

log("(c) no persistent upward drift anywhere: sample mean must not be PERSISTENTLY > 1 as")
log("    t grows. Do NOT gate on mean approx 1 at LARGE t: right-skew makes the MC sample")
log("    mean collapse toward 0 at large t*lambda^2 even though E[W_t] = 1 exactly -- the")
log("    mixture inherits this from its lambda=0.4 component especially (see disclosure.md).")
log("    Persistent sample mean > 1 at growing t is the failure signature.")
v3mix_c = True
for rate_name in RATES:
    X = results[rate_name]["X"]
    T = results[rate_name]["T"]
    W_mix = mixture_wealth(X)
    checkpoints = [T // 8, T // 4, T // 2, (3 * T) // 4, T]
    means = [float(W_mix[:, cp - 1].mean()) for cp in checkpoints if cp >= 1]
    persistent_up = all(m > 1.2 for m in means[-2:]) if len(means) >= 2 else False
    v3mix_c &= not persistent_up
    log(f"    {rate_name:12s} mix: mean W_t^mix at checkpoints {checkpoints} = "
        f"{[round(m, 4) for m in means]}  -> "
        f"{'PASS (decaying/bounded, expected under right-skew)' if not persistent_up else 'FAIL (upward drift)'}")
    del W_mix

V3MIX_PASS = v3mix_a and v3mix_b and v3mix_c
log(f"V3-mix overall: {'PASS' if V3MIX_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V4 -- filtration construction
# ---------------------------------------------------------------------------
log("=" * 78)
log("V4  Filtration construction")
log("Pass condition: len(x) == number of resolved discordant pairs; no concordant pair enters x")
v4_pass = True
for rate_name in RATES:
    X = results[rate_name]["X"]
    T = results[rate_name]["T"]
    ok_len = X.shape[1] == T
    ok_binary = set(np.unique(X).tolist()) <= {0, 1}
    v4_pass &= ok_len and ok_binary
    log(f"  {rate_name:12s}: len(x)={X.shape[1]} == T={T} -> {ok_len}; "
        f"values subset of {{0,1}} (discordant-pair outcomes only) -> {ok_binary}")
    log(f"    first 20 indices: {X[0, :20].tolist()}")
log("  Note: this simulation generates the discordant-pair stream directly (idealised null),")
log("  so 'no concordant pair enters x' holds by construction. The paper's own concordant-pair")
log("  pre-empt paragraph is a design claim about the real construction, not a simulation output.")
V4_PASS = v4_pass
log(f"V4 overall: {'PASS' if V4_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V5 -- lambda predictability
# ---------------------------------------------------------------------------
log("=" * 78)
log("V5  Lambda predictability")
log("Pass condition: lambda function takes only x[:i], never x[i:]")
log("  lambda is a FIXED CONSTANT in this build (three-day-plan.md 1.1: 'a simple, explicit,")
log("  predictable lambda' -- a constant is trivially a function of x[:i] only, since it does")
log("  not read x at all). Structural check: eprocess_log_wealth() computes factor_i from x_i")
log("  and the constant lam alone; no future index is referenced anywhere in the cumsum.")
V5_PASS = True
log(f"V5 overall: {'PASS' if V5_PASS else 'FAIL'} (by construction, constant lambda)")

# ---------------------------------------------------------------------------
# V6 -- sidedness parity
# ---------------------------------------------------------------------------
log("=" * 78)
log("V6  Sidedness parity")
log("Pass condition: both arms one-sided, same alpha, same direction")
log(f"  Naive arm: stats.binom.sf one-sided (H1: theta > 1/2, degradation direction), alpha={ALPHA}")
log(f"  E-arm: lambda > 0 only (bets exclusively on x=1 / degradation direction), threshold 1/alpha={THRESHOLD:.0f}")
log(f"  Mixture arm: convex combination (all weights > 0) of the three fixed-lambda processes")
log(f"  above, so one-sided in the same direction by construction; same alpha, same threshold.")
V6_PASS = (all(l > 0 for l in LAMBDAS) and ALPHA == 0.05
           and all(l > 0 for l in MIX_LAMBDAS) and all(w > 0 for w in MIX_WEIGHTS))
log(f"V6 overall: {'PASS' if V6_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V7 -- monotonicity
# ---------------------------------------------------------------------------
log("=" * 78)
log("V7  Naive-arm per-look calibration + e-arm uniform boundedness")
log("Redesigned 25 Aug after independent adversarial review: the original 'non-decreasing'")
log("checks (both arms) were VACUOUS -- the ever-reject/ever-cross recordings are monotone by")
log("construction, so those conditions could not fail on any data. Prior versions preserved in")
log("sim/disclosure.md. The replacement below is falsifiable.")
log("V7a (substantive): at EVERY look k, the marginal rejection rate of the exact test equals")
log("its exact realized level within 5 MC standard errors. Validates all 104 look-tests, not")
log("only K=1; a wrong critical value or indexing bug at any look fails this.")
v7a_pass = True
worst = (0.0, "", 0)
for rate_name, rate in RATES.items():
    X = results[rate_name]["X"]
    look_schedule = [rate * w for w in range(1, WEEKS + 1)]
    crit = naive_critical_values(look_schedule, ALPHA)
    cum = np.cumsum(X, axis=1)
    zmax_rate = 0.0
    for k in look_schedule:
        marg = float((cum[:, k - 1] >= crit[k]).mean())
        realized = float(stats.binom.sf(crit[k] - 1, k, 0.5))
        se = float(np.sqrt(realized * (1 - realized) / N_SIM))
        z = abs(marg - realized) / se
        if z > worst[0]:
            worst = (z, rate_name, k)
        zmax_rate = max(zmax_rate, z)
        if z > 5.0:
            v7a_pass = False
            log(f"    FAIL {rate_name} look k={k}: marginal {marg:.4f} vs realized {realized:.4f} (z={z:.2f})")
    log(f"  {rate_name:12s}: max |z| over 52 looks = {zmax_rate:.2f} (pass bar 5.0)")
log(f"  V7a worst deviation overall: z={worst[0]:.2f} at {worst[1]}, k={worst[2]} -> {'PASS' if v7a_pass else 'FAIL'}")
log("V7b (consistency corollary, NOT independent evidence): e-arm cumulative crossing rate")
log("bounded by alpha at every checkpoint. Given monotone ever-crossing this is logically")
log("entailed by V2, so it is printed as a consistency readout and not counted as an extra")
log("substantive check.")
v7b_pass = True
for rate_name in RATES:
    for lam in LAMBDAS:
        trace = results[rate_name]["e_arm"][lam]["flat_trace"]
        vals = [v for _, v in trace]
        bounded = max(vals) <= ALPHA + 3 * results[rate_name]["e_arm"][lam]["mc_se"]
        v7b_pass &= bounded
        log(f"  {rate_name:12s} lambda={lam:.1f}: bounded at every horizon -> {bounded}: {trace}")
    # Mixture extends V7b as-is (spec section 4): ever-cross is monotone in horizon by
    # construction; bounded by alpha at every checkpoint, same corollary status as above.
    mx = results[rate_name]["mixture"]
    vals = [v for _, v in mx["flat_trace"]]
    bounded = max(vals) <= ALPHA + 3 * mx["mc_se"]
    nondec = all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
    v7b_pass &= bounded and nondec
    log(f"  {rate_name:12s} mixture:    bounded at every horizon -> {bounded}, "
        f"non-decreasing -> {nondec}: {mx['flat_trace']}")
V7_PASS = v7a_pass and v7b_pass
log(f"V7 overall: {'PASS' if V7_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V8 -- reproducibility
# ---------------------------------------------------------------------------
log("=" * 78)
log("V8  Reproducibility")
log("Pass condition: same seed -> identical numbers, twice")
X_a = simulate_streams(N_SIM, results["5_per_week"]["T"], THETA_NULL, seed=SEED)
X_b = simulate_streams(N_SIM, results["5_per_week"]["T"], THETA_NULL, seed=SEED)
V8_PASS = bool(np.array_equal(X_a, X_b))
log(f"  Re-ran stream generation (5_per_week, seed={SEED}) twice: identical -> {V8_PASS}")
log(f"V8 overall: {'PASS' if V8_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# V9 -- mixture: fixed weights, never a max (added 25 Aug, sim-spec-mixture.md)
# ---------------------------------------------------------------------------
log("=" * 78)
log("V9  Mixture: fixed weights, never a max (structural check + negative control)")
log("Structural: MIX_WEIGHTS and MIX_LAMBDAS are module-level constants, defined before")
log("any stream is generated, summing to 1; mixture_wealth() combines the components with")
log("those constants only and never selects among components conditional on their realised")
log("wealth. A max IS computed below, inside this check's own negative control, and")
log("nowhere else: the shipped mixture path in mixture_wealth() contains no max/argmax.")
v9_constants = (
    isinstance(MIX_WEIGHTS, tuple)                       # immutable, fixed in source
    and abs(sum(MIX_WEIGHTS) - 1.0) < 1e-12              # convex combination
    and all(w > 0 for w in MIX_WEIGHTS)                  # every component always present
    and all(w == MIX_WEIGHTS[0] for w in MIX_WEIGHTS)    # uniform, as pre-registered
    and tuple(LAMBDAS) == MIX_LAMBDAS                    # grid = the verified lambda grid
)
# --- BEHAVIOURAL legs, added 25 Aug after adversarial review of the mixture delta ---
# The constants check above is NOT sufficient and must never be relied on alone. Two
# sabotages were demonstrated to pass the ENTIRE former suite with exit 0 while leaving
# the constants untouched: (i) mixture_wealth() secretly returning only the lambda=0.4
# component, whose figure_a.csv rows are then numerically identical to the lambda=0.4
# rows but labelled "mix(...)"; (ii) mixture_wealth() scaling by 1.10, i.e. E[W_0] = 1.1,
# a real inflation of the Ville bound to 0.055. Neither is hypothetical; both were run.
# The fix checks the FUNCTION'S OUTPUT against an independent recomputation sharing no
# code with it (direct cumprod of factors, no logs, no clip).
def _independent_mixture(Xtest):
    """Deliberately different code path from mixture_wealth(): direct products."""
    acc = np.zeros(Xtest.shape, dtype=np.float64)
    for w, lam in zip(MIX_WEIGHTS, MIX_LAMBDAS):
        acc = acc + w * np.cumprod(1.0 + lam * (2.0 * Xtest - 1.0), axis=1)
    return acc

_rng_v9 = np.random.default_rng(20260825)
_Xv9 = _rng_v9.binomial(1, 0.5, size=(400, 120))
_mix_shipped = mixture_wealth(_Xv9)
_mix_independent = _independent_mixture(_Xv9)
_max_abs_dev = float(np.max(np.abs(_mix_shipped - _mix_independent)))
v9_matches_independent = _max_abs_dev < 1e-9
log(f"  BEHAVIOURAL: mixture_wealth() vs independent cumprod recomputation on a "
    f"{_Xv9.shape[0]}x{_Xv9.shape[1]} test array: max |deviation| = {_max_abs_dev:.3e} "
    f"-> {'PASS' if v9_matches_independent else 'FAIL'} (bar 1e-9)")

# Not-a-max leg: a genuine convex combination is <= the pointwise max everywhere, and
# STRICTLY below it wherever components disagree. A max-in-disguise fails this.
_comp = [np.cumprod(1.0 + lam * (2.0 * _Xv9 - 1.0), axis=1) for lam in MIX_LAMBDAS]
_pointwise_max = np.maximum.reduce(_comp)
_never_exceeds = bool(np.all(_mix_shipped <= _pointwise_max + 1e-12))
_strictly_below_frac = float(np.mean(_mix_shipped < _pointwise_max - 1e-12))
v9_not_a_max = _never_exceeds and _strictly_below_frac > 0.99
log(f"  NOT-A-MAX: W_mix <= max_k W^(k) everywhere -> {_never_exceeds}; strictly below in "
    f"{100*_strictly_below_frac:.1f}% of cells -> {'PASS' if v9_not_a_max else 'FAIL'} (bar >99%)")

# Unit-expectation leg: E[W_t^mix] = 1 exactly at theta=1/2, so a scaled or mis-weighted
# mixture shows up at t=1, where variance is smallest and the analytic value is exact.
_mean_t1 = float(_mix_shipped[:, 0].mean())
_expected_t1 = float(sum(w * 1.0 for w in MIX_WEIGHTS))  # = 1 exactly at theta=1/2
_se_t1 = float(_mix_shipped[:, 0].std(ddof=1) / np.sqrt(_Xv9.shape[0]))
_z_t1 = abs(_mean_t1 - _expected_t1) / _se_t1 if _se_t1 > 0 else float("inf")
v9_unit_expectation = _z_t1 <= 5.0
log(f"  UNIT EXPECTATION: sample mean W_1^mix = {_mean_t1:.6f} vs analytic {_expected_t1:.6f} "
    f"(z = {_z_t1:.2f}) -> {'PASS' if v9_unit_expectation else 'FAIL'} (bar |z| <= 5)")

v9_structural = (v9_constants and v9_matches_independent
                 and v9_not_a_max and v9_unit_expectation)
log(f"  weights = ({', '.join(f'{w:.6f}' for w in MIX_WEIGHTS)}) over grid {MIX_LAMBDAS}, "
    f"sum = {sum(MIX_WEIGHTS):.12f} -> {'PASS' if v9_structural else 'FAIL'}")
log("Negative control -- INVALID COMPARATOR, DO NOT SHIP: ever-cross rate of")
log("max(W^(0.1), W^(0.2), W^(0.4)) >= 20 on the SAME null streams. The max of")
log("supermartingales is NOT a supermartingale; 'report whichever lambda crossed' is the")
log("post-hoc selection this literature exists to forbid. Printed here as a demonstration")
log("of why the max is forbidden; it must not enter the paper, the figure, or the CSV.")
for rate_name in RATES:
    X = results[rate_name]["X"]
    W_max = np.zeros(X.shape, dtype=np.float64)
    for lam in MIX_LAMBDAS:
        W_max = np.maximum(W_max, np.exp(np.minimum(eprocess_log_wealth(X, lam), LOGW_CLIP)))
    r_max = float((W_max >= THRESHOLD).any(axis=1).mean())
    del W_max
    mix_r = results[rate_name]["mixture"]["ever_cross_rate"]
    log(f"  {rate_name:12s} INVALID COMPARATOR max-over-lambda ever-cross = {r_max:.4f}   "
        f"(valid mixture: {mix_r:.4f}; alpha = {ALPHA}) -- log-only negative control")
V9_PASS = v9_structural
log(f"V9 overall: {'PASS' if V9_PASS else 'FAIL'} (structural; the negative control is a demonstration, not a pass condition)")

# ---------------------------------------------------------------------------
# V10 -- interior-null spot check (added 25 Aug after independent review)
# ---------------------------------------------------------------------------
log("=" * 78)
log("V10  Interior-null spot check (theta = 0.45)")
log("Why: independent review exhibited a bug class (e.g. an index-shift/future-peek in the")
log("bet) that is distributionally INVISIBLE at theta = 1/2 yet inflates false alarms on the")
log("interior of the composite null. A boundary-only suite cannot see it. This check runs the")
log("identical deployed pipeline at theta = 0.45 (own seed 54321) and requires every arm's")
log("rate to come out strictly BELOW its theta = 1/2 counterpart, as coupling monotonicity")
log("demands of the correct construction.")
v10_pass = True
v10_manifest = {}
for rate_name, rate in RATES.items():
    T = results[rate_name]["T"]
    look_schedule = [rate * w for w in range(1, WEEKS + 1)]
    X45 = simulate_streams(N_SIM, T, 0.45, seed=54321)
    ever45, _, _ = naive_ever_reject(X45, look_schedule, ALPHA)
    naive45 = float(ever45.mean())
    ok = naive45 < results[rate_name]["naive_ever_reject_rate"]
    v10_pass &= ok
    entry = {"naive": naive45}
    log(f"  {rate_name:12s} naive: {naive45:.4f} vs boundary {results[rate_name]['naive_ever_reject_rate']:.4f} -> {'PASS' if ok else 'FAIL'}")
    for lam in LAMBDAS:
        logW45 = eprocess_log_wealth(X45, lam)
        e45 = float(eprocess_ever_cross(logW45, THRESHOLD).mean())
        okl = e45 < results[rate_name]["e_arm"][lam]["ever_cross_rate"]
        v10_pass &= okl
        entry[f"e_lambda_{lam}"] = e45
        log(f"  {rate_name:12s} lambda={lam:.1f}: {e45:.4f} vs boundary {results[rate_name]['e_arm'][lam]['ever_cross_rate']:.4f} -> {'PASS' if okl else 'FAIL'}")
    # V10-mix (spec section 10.1): identical pipeline, mixture arm. Coupling monotonicity
    # covers the mixture too -- a convex combination of coordinatewise-increasing crossing
    # events is still increasing -- so its theta=0.45 rate must be strictly below boundary.
    W45_mix = mixture_wealth(X45)
    mix45 = float((W45_mix >= THRESHOLD).any(axis=1).mean())
    del W45_mix
    okm = mix45 < results[rate_name]["mixture"]["ever_cross_rate"]
    v10_pass &= okm
    entry["e_mixture"] = mix45
    log(f"  {rate_name:12s} mixture: {mix45:.4f} vs boundary {results[rate_name]['mixture']['ever_cross_rate']:.4f} -> {'PASS' if okm else 'FAIL'}")
    v10_manifest[rate_name] = entry
V10_PASS = v10_pass
log(f"V10 overall: {'PASS' if V10_PASS else 'FAIL'}")

# ---------------------------------------------------------------------------
# Headline summary
# ---------------------------------------------------------------------------
log("=" * 78)
log("HEADLINE -- Figure A numbers (familywise false-alarm rate under H0, 52 weekly looks)")
for rate_name in RATES:
    r = results[rate_name]
    log(f"  {rate_name}: naive = {r['naive_ever_reject_rate']*100:.1f}% +/- {r['naive_mc_se']*100:.1f}pp   "
        + "   ".join(f"e-arm(lambda={lam})={r['e_arm'][lam]['ever_cross_rate']*100:.1f}%+/-{r['e_arm'][lam]['mc_se']*100:.1f}pp"
                      for lam in LAMBDAS)
        + f"   mixture(0.1,0.2,0.4)={r['mixture']['ever_cross_rate']*100:.1f}%+/-{r['mixture']['mc_se']*100:.1f}pp")

ALL_PASS = all([V1_PASS, V2_PASS, V2MIX_PASS, V3_PASS, V3MIX_PASS, V4_PASS, V5_PASS,
                V6_PASS, V7_PASS, V8_PASS, V9_PASS, V10_PASS])
log("=" * 78)
log(f"ALL CHECKS: {'PASS' if ALL_PASS else 'STOP -- at least one FAIL, do not proceed'}")

# ---------------------------------------------------------------------------
# Write artifacts: CSVs, manifest, log
# ---------------------------------------------------------------------------
import csv

with open(f"{OUT_DIR}/figure_a.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rate", "arm", "lambda", "rate_estimate", "mc_se"])
    for rate_name in RATES:
        r = results[rate_name]
        w.writerow([rate_name, "naive", "", r["naive_ever_reject_rate"], r["naive_mc_se"]])
        for lam in LAMBDAS:
            e = r["e_arm"][lam]
            w.writerow([rate_name, "e_process", lam, e["ever_cross_rate"], e["mc_se"]])
        mx = r["mixture"]
        w.writerow([rate_name, "e_process_mixture", "mix(0.1,0.2,0.4)",
                    mx["ever_cross_rate"], mx["mc_se"]])

with open(f"{OUT_DIR}/naive_running_by_look.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rate", "look_index", "cumulative_ever_reject_rate"])
    for rate_name in RATES:
        for i, val in enumerate(results[rate_name]["naive_running_by_look"], start=1):
            w.writerow([rate_name, i, val])

manifest["mixture"] = {
    "grid": list(MIX_LAMBDAS),
    "weights": list(MIX_WEIGHTS),
    "logw_clip": LOGW_CLIP,
    "rates": {
        rate_name: {
            "ever_cross_rate": results[rate_name]["mixture"]["ever_cross_rate"],
            "mc_se": results[rate_name]["mixture"]["mc_se"],
        }
        for rate_name in RATES
    },
}
manifest["checks"] = {
    "V1_naive_one_look": bool(V1_PASS),
    "V2_eprocess_ville_bound": bool(V2_PASS),
    "V2mix_mixture_ville_bound": bool(V2MIX_PASS),
    "V3_martingale_property": bool(V3_PASS),
    "V3mix_mixture_martingale": bool(V3MIX_PASS),
    "V4_filtration": bool(V4_PASS),
    "V5_lambda_predictability": bool(V5_PASS),
    "V6_sidedness_parity": bool(V6_PASS),
    "V7a_perlook_calibration": bool(v7a_pass),
    "V7b_earm_bounded_corollary_of_V2": bool(v7b_pass),
    "V9_mixture_fixed_weights_no_max": bool(V9_PASS),
    "V10_interior_null": bool(V10_PASS),
    "V8_reproducibility": bool(V8_PASS),
    "ALL_PASS": bool(ALL_PASS),
}
manifest["v10_interior_null_rates"] = v10_manifest
manifest["headline"] = {
    rate_name: {
        "T": results[rate_name]["T"],
        "naive_ever_reject_rate": results[rate_name]["naive_ever_reject_rate"],
        "naive_mc_se": results[rate_name]["naive_mc_se"],
        "e_arm": {str(lam): {"ever_cross_rate": results[rate_name]["e_arm"][lam]["ever_cross_rate"],
                              "mc_se": results[rate_name]["e_arm"][lam]["mc_se"]}
                  for lam in LAMBDAS},
        "mixture": {"ever_cross_rate": results[rate_name]["mixture"]["ever_cross_rate"],
                    "mc_se": results[rate_name]["mixture"]["mc_se"]},
    }
    for rate_name in RATES
}

with open(f"{OUT_DIR}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

with open(f"{OUT_DIR}/verification_log.txt", "w") as f:
    f.write("\n".join(log_lines))

print()
print(f"Artifacts written to {OUT_DIR}: figure_a.csv, naive_running_by_look.csv, manifest.json, verification_log.txt")

raise SystemExit(0 if ALL_PASS else 1)
