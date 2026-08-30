# Verification suite: Three Places a Model-Replacement Gate Loses Its Guarantee

Everything needed to reproduce every number in the paper. No GPU, no API keys.

**Dependencies:** `numpy`, `scipy` (all scripts); `matplotlib` (only `figure_final.py`);
`pandas` and `pyarrow` (only the two `rho/` scripts that read the parquet dataset).

**Runtime:** the check suite takes seconds and `experiment_a.py` about half a minute. The
only slow step is the one-time MultiPL-E download needed by the `rho/` scripts.

## Reproducing the paper's numbers

    python3 mathcheck/final_check_v2.py

Seventeen legs, each keyed to a sentence in the paper that it licenses, each printing its
own tolerance. It re-simulates Levels 2 and 3; Level 1 and the rho estimates are checked
against the artifacts committed here, which `experiment_a.py` and the two `rho/` scripts
regenerate. Exits non-zero on any failure. This is the single command that checks the
paper. A sixteenth check was retired when Table 1 was folded into prose: it verified a
row at rho = 0.75 that the paper no longer prints, so it licensed no sentence. It survives
as a bare assertion in the same file, pinning the simulator at a second rho, but it is not
counted, because every counted leg has to correspond to something a reader can point at.

## By level

**Level 1** `experiment_a.py` — 10,000 replicates, seed 12345, alpha 0.05, threshold 20,
lambda in {0.1, 0.2, 0.4}. Ten internal checks V1 to V10 halt the run on failure.
Outputs `figure_a.csv`, `naive_running_by_look.csv`, `manifest.json`, and overwrites
`verification_log.txt`.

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
when its recorded `statuses` entry is `OK`. The parquet files are not in this repository. Fetch them once with:

    pip install huggingface_hub
    huggingface-cli download bigcode/MultiPL-E-completions --repo-type dataset \
        --include 'humaneval.py.bigcode_15b_*00m.0.8.reworded*' \
        --include 'humaneval.py.starcoder.0.8.reworded*' \
        --local-dir rho/data

`mathcheck/final_check_v2.py` does **not** need the dataset: it checks the paper's rho
against the cached estimates in `rho/rho_anova.json` and `rho/rho_measured.json`, which are
in this repository. Only the two `rho/` scripts re-derive those estimates from raw data.

`anova_icc.py` prints the negative control, one model paired against itself, where the
correlation is zero by construction: it returns 0.001. `correct_rho.py` measures the same
quantity as an estimation-noise floor of 0.06 for the split-half estimator, and subtracts
it; the two numbers are not comparable and neither is a bug.

## Supporting

`mathcheck/design_effect.py` checks the alpha^(1/D) scaling across thirteen configurations.
`mathcheck/endpoint_stress.py` sweeps the terminal-value result across items, bet size and R,
and is the reason the paper reports it as an operating point rather than a general fact.
`figure_final.py` draws Figure 1 from the outputs above.

## Every file in this repository

Nothing here is left over. If a file is not in this list, it does not belong.

| File | What it is |
|---|---|
| `README.md` | this file |
| `mathcheck/final_check_v2.py` | **the one command.** Seventeen legs, each keyed to a sentence in the paper |
| `experiment_a.py` | Level 1: repeated looks. Ten internal checks V1-V10 |
| `mathcheck/level2_at_measured_rho.py` | Level 2: the clustered stream at the measured correlation |
| `mathcheck/level3_gate.py` | Level 3: the stored-baseline gate |
| `rho/correct_rho.py` | the split-half estimator with the same-model noise floor subtracted. **Produces the 0.118 the paper cross-checks against**, into `rho_measured.json` |
| `rho/anova_icc.py` | the one-way moment estimator. Produces the paper's primary rho = 0.152 and the negative control, into `rho_anova.json` |
| `rho/measure_rho.py` | the same split-half idea over all twelve ordered pairs, uncorrected. Diagnostic only; writes `rho_split_pairs.json` |
| `mathcheck/design_effect.py` | the alpha^(1/D) scaling check, thirteen configurations |
| `mathcheck/endpoint_stress.py` | the sweep that demoted the endpoint result to an operating point |
| `figure_final.py` | draws Figure 1 |
| `verification_log.txt` | the recorded output of a full run |
| `manifest.json`, `figure_a.csv`, `naive_running_by_look.csv` | Level 1 outputs and run metadata |
| `rho/rho_measured.json`, `rho/rho_anova.json` | cached rho estimates and the negative control, so the numbers can be checked without re-downloading the dataset |

The `mathcheck/` folder is the verification suite; the name is an artifact of how it was
built, not a separate thing from the tests.

The suite also carries a fixed-weight mixture arm over the same lambda grid, which the
paper does not report; check V9 guards it against post-hoc lambda selection.
