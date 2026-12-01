# Beyond Candidate Recall: Partial Identification of Constrained Recommendation Correction

This package contains the analysis and figure code for result-level reproduction. It is intended to be used with a copy of the authorized research archive. It contains mathematical checks, synthetic examples and an aggregate reference report. It omits the manuscript sources, submission materials, original datasets, household-level records, ranked lists and checkpoints.

## Run without research data

Use Python 3.11 and run these commands from the directory containing this README.

```bash
python -m pip install -r requirements.txt
python replay_grocery.py --demo
python V11_FINAL/02_mathematical_patches/test_v11.py
python V11_FINAL/02_mathematical_patches/check_theorems.py
python V11_FINAL/02_mathematical_patches/verify_archive.py --synthetic-only --output synthetic_verification.json
```

## Reproduce results with the authorized archive

Use the root of the original research archive. Retain the input paths listed in `reproduce_paper.py`. The original data providers govern access. The paper's Supplementary Material, Section S5, documents dataset sources, time splits and model configurations.

```bash
python reproduce_paper.py --archive-root PATH_TO_ARCHIVE --output replay_output
python V11_FINAL/02_mathematical_patches/verify_archive.py --archive-root PATH_TO_ARCHIVE --output z2_verification.json
```

The first command regenerates the six-task summaries, seven initial grocery lists, strict candidate-support reversals, paired bootstrap intervals, gain attribution checks and figure panels. Pass `--raw-grocery` to also verify the archived grocery ranks against the original transaction records. The second command checks the identification endpoints by enumeration. `replay_output` must be a new directory. The commands read the archive in place and write derived results locally.

The reference run yielded 10,906 user-task queries and 278,075 Z2 endpoint pairs with zero disagreements. Among the 2,129 grocery households, the budget-averaged capacity contrast was −12.70 percentage points at B100 and +16.06 at full legal support, with 433 strict endpoint reversals. This package replays archived evaluations. Full author-budget BTBR and TIDE retraining remains outside the verified scope.

`AI_USE.md` documents the source audit and known assistance. `SOURCE_MANIFEST.csv` lists every packaged file and its SHA-256 digest.
