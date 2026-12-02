# Cheater Hunt in Jade Arena — Project 02

Detecting rule-breaking accounts in a fictional 5v5 shooter from behavioural logs alone.
One Python file reads eight relational tables, builds 736 player-level features, and blends
two tree ensembles under a strict CPU-only, offline, single-file budget.

The interesting part is not the model. It is the decision behind the threshold: at a 4% positive
rate, a false accusation costs a real player their account, so the deployed operating point is
chosen for **precision (≈91%)** at the cost of **recall (≈46%)** — and that trade-off is written
down rather than hidden inside an F1 score.

## Results

| Data | Precision | Recall | F1 |
|---|---:|---:|---:|
| Development, out-of-fold (deployed threshold) | 91.39 | 49.29 | 64.04 |
| Validation (deployed threshold) | 89.80 | 55.00 | 68.22 |
| Hidden test, platform run | ≈91.3 | ≈45.8 | 61.04 |

Validation ROC AUC **0.9775**, versus 0.766 for logistic regression and 0.878 for a random
forest on the same 30 aggregate features. Three platform submissions at different thresholds
scored 61.04 / 61.02 / 61.04 — the operating point sits on a flat top of the precision–recall
curve, so the remaining gap is a ceiling of the representation, not a tuning failure.

![Validation ROC AUC by model](figures/fig-model-light.png)

## How it works

1. **Assemble** — eight CSVs (4,160 players, 90k matches, 208k player-match rows, 83k logins).
   Joins are narrowed to the columns needed before any large relational operation.
2. **Describe behaviour over time** — season aggregates plus block-contrast features: for each
   metric, the best contiguous block of 8 or 16 matches is compared with the rest of that
   player's season in their own standard-deviation units. Single aggregates alone score only
   0.48–0.61 AUC; the change over time carries the signal.
3. **Model** — 736 candidate features, ranked on development labels inside the cross-validation
   loop; 5-fold stratified CV; histogram gradient boosting blended with a random forest.
4. **Choose the operating point** — threshold selected on out-of-fold development scores, not on
   the development-optimal F1, which collapses on validation (71.72 → 45.92).

## Repository layout

```
project_02_template.py   the whole pipeline and its evidence checks
EVIDENCE_MEMO.md         decisions, rejected hypotheses, measured ceiling (EN + 中文)
requirements.txt         pinned environment used for the submission
figures/                 the two charts quoted in the memo
data/                    where to put the course CSVs (not redistributed)
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python project_02_template.py --check-data   # table sizes only
python project_02_template.py                # full run, writes suspected_cheaters.txt
```

Place the course `Datasets/` directory next to `project_02_template.py` first. The data is not
included in this repository.

## Evidence, not just output

`INVESTIGATION_LOG` and the `IC1`–`IC13` checks print every number quoted above on each run:
baseline comparisons, single-feature AUCs, the counterexample that killed the development-optimal
threshold, and the label leak described below.

## One thing this project refuses to do

Matches are built from fixed opponent pairs, so each player meets the same rival all season.
`P(rival positive | player positive) = 0.536` against a base rate of 0.087 — a strong leakage
channel that would have raised the score. The brief forbids transferring labels between accounts
through relationships, so it is used in no feature, rule or output. It survives only as
`rival_leak_check()`, which prints the measurement so the decision stays auditable.

## Limitations

- One synthetic dataset: the AUC measures fit to this generator, not to a live game.
- Hand-designed features; a learned sequence model might find structure these miss.
- Probabilities are uncalibrated — they rank well, but 0.9 is not a 90% chance.

## Author

Course project for CISC7204, University of Macau, 2026.
