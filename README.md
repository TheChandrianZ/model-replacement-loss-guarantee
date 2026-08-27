# Verification suite: Three Places a Model-Replacement Gate Loses Its Guarantee

Everything needed to reproduce every number in the paper. Pure numpy, scipy, pandas.
No GPU, no API keys. Total runtime about fifteen minutes.

## Reproducing the paper's numbers

    python3 mathcheck/final_check_v2.py

Seventeen legs, each keyed to a sentence in the paper that it licenses, each printing its
own tolerance. Exits non-zero on any failure. This is the single command that checks the
paper. A sixteenth check was retired when Table 1 was folded into prose: it verified a
row at rho = 0.75 that the paper no longer prints, so it licensed no sentence. It survives
as a bare assertion in the same file, pinning the simulator at a second rho, but it is not
counted, because every counted leg has to correspond to something a reader can point at.

## By level

**Level 1** `experiment_a.py` — 10,000 replicates, seed 12345, alpha 0.05, threshold 20,
lambda in {0.1, 0.2, 0.4}. Ten internal checks V1 to V10 halt the run on failure.
Outputs `figure_a.csv` and `manifest.json`. Roughly nine seconds.

**Level 2** `mathcheck/level2_at_measured_rho.py` — the clustered stream at the measured
correlation. Item propensities are Beta(kappa, kappa) with kappa chosen so that
rho = 1/(2 kappa + 1); entries within an item are conditionally independent given the
propensity. 200 items, 4,000 replicates, seed 777.

**Level 3** `mathcheck/level3_gate.py` — the stored-baseline gate. Incumbent and candidate
are exactly equivalent at accuracy 0.7 on 2,000 items; the incumbent's stored answers are
the best of C runs by measured score. 4,000 replicates, seed 2026.

## The measured correlation

    python3 rho/anova_icc.py        # moment estimator, the paper's primary
    python3 rho/correct_rho.py      # split-half cross-check plus noise floor

Data: `bigcode/MultiPL-E-completions` on HuggingFace, splits
`humaneval.py.{bigcode_15b_200m, bigcode_15b_400m, bigcode_15b_1000m, starcoder}.0.8.reworded`,
200 samples per problem at temperature 0.8, 161 problems. A completion counts as correct
when its recorded `statuses` entry is `OK`. Download happens automatically on first run.

Both scripts print the negative control: one model paired against itself, where the
correlation is zero by construction. The moment estimator returns 0.001 there.

## Supporting

`design_effect.py` checks the alpha^(1/D) scaling across thirteen configurations.
`endpoint_stress.py` sweeps the terminal-value result across items, bet size and R, and is
the reason the paper reports it as an operating point rather than a general fact.
`disclosure.md` records what two adversarial reviews of this suite found, including the
checks that were vacuous before they were rewritten.
