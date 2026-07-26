# Archive — Historical Versions

This directory contains superseded versions of the project preserved for reference only.
**Do not edit these; the canonical source of truth is `../src/`.**

## Contents

### `previous_version/`
An earlier iteration of the DHOF network that predates the 5×5 repeated CV protocol,
the Nadeau–Bengio corrected t-test, the VICReg variance-preservation loss, and the
expanded baseline suite (CoxNet, RSF). Both `src/` and `configs/` sub-directories are
empty; the relevant code has since been superseded by the current `../src/` implementation.

### `classification_version/`
An experimental branch that framed the survival task as a binary classification problem
(alive/dead at a fixed horizon) instead of a proportional-hazard regression. Results
were materially worse (lower C-index, no log-rank calibration) and the branch was
abandoned. Both `src/` and `configs/` sub-directories are empty; retained for audit
lineage only.
