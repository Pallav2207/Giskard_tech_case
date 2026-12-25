# Credit Scoring with Data Augmentation: 2023 case, 2026 revisit

Improving an imbalanced credit-scoring logistic regression model with domain-driven data augmentation, then revisiting the same work three years later with cross-validation, slice analysis, calibration and fairness checks.

Originally a 2023 Giskard internship interview task. The original notebooks are preserved untouched in `notebooks/2023-original/`. The 2026 revisit in `src/revisit.py` reruns the question with the evidence discipline of a working retail risk modeller. Both are part of the story.

## The task (2023)

German Credit data, 1,000 applicants, 30% default. Improve a logistic regression baseline using at least two data augmentation techniques, focused on underperforming slices, driven by domain knowledge rather than brute force, without overfitting the validation set. Named weak slices: `credit_history` paid duly at this bank, `purpose` Other, `duration_in_month` 36, `account_check_status` under 0 DM.

## What I did in 2023

- Rejected accuracy for an imbalanced credit problem; optimised default recall and the precision-recall trade-off, arguing false negatives cost the business most. Noted reject-inference bias unprompted.
- Domain features: monthly debt payment ratio, log credit amount, age/duration/amount binning.
- Weight-of-evidence encoding instead of one-hot, from credit-scoring practice, inside the sklearn pipeline.
- SMOTE / SMOTETomek inside an imbalanced-learn pipeline, so resampling touched training data only. Calibration on the final model.
- Single 80/20 test result: default recall 0.53 to 0.85 (+32 percentage points), precision 0.60 to 0.54, AUC 0.8186 to 0.8233.

## What the 2026 revisit found

Repeated stratified 5-fold cross-validation (4 repeats), default = 1, all preprocessing, WOE, resampling and calibration fit inside folds. Expected cost assumes a missed default costs 5x a wrongly flagged good applicant. Full tables in `results/`.

| Model | ROC AUC | PR AUC | Brier | Default precision | Default recall | Expected cost | Approval rate |
|---|---|---|---|---|---|---|---|
| Base one-hot | 0.784 | 0.614 | 0.167 | 0.629 | 0.492 | 0.850 | 0.765 |
| WOE | 0.787 | 0.620 | 0.165 | 0.637 | 0.475 | 0.869 | 0.776 |
| WOE + class_weight | 0.787 | 0.614 | 0.186 | 0.537 | 0.710 | 0.620 | 0.602 |
| WOE + SMOTETomek + calibration (2023 final) | 0.784 | 0.617 | 0.187 | 0.537 | 0.708 | 0.622 | 0.603 |
| WOE + cost threshold (chosen in-fold) | 0.787 | 0.620 | 0.165 | 0.422 | 0.878 | 0.549 | 0.372 |

Findings:

1. **SMOTE did not improve ranking.** AUC and PR AUC are flat across all variants. The 2023 recall gain was an operating-point shift, and `class_weight="balanced"` reproduces it exactly (recall 0.710 vs 0.708, same cost) with far less machinery. Resampling also worsened Brier score despite calibration, because it distorts the prior.
2. **The cheapest model is a threshold, not augmentation.** Choosing the decision threshold by expected cost inside each training fold gives the lowest cost and 0.878 recall, but approval rate falls to 37%. That is a business constraint conversation, not a modelling one: cost ratio and approval-rate floor must be set together.
3. **The named slices did improve, unevenly.** Out-of-fold default recall, base to 2023 final: account under 0 DM 0.674 to 0.881 (n=274), duration 36m 0.622 to 0.811 (n=83), purpose Other 0.636 to 0.727 (n=50), credit history paid duly 0.857 to 0.964 (n=49, already strong). Small slices, wide intervals: see `results/slice_metrics.csv`.
4. **Fairness needs a decision, not a default.** Approval rates differ by sex (female 0.53 vs male 0.64 under the 2023 final model) and the foreign_worker slice is too small to judge (n=37 in one group). Sensitive attributes should be excluded or justified explicitly in a production scorecard, with slice monitoring either way.
5. **Scorecard view:** account_check_status carries the most information (IV 0.66), then credit_history (0.29) and savings (0.19). See `results/information_value.csv`. A simulated drift scenario (duration +25%, amount +30%) moves mean PD from 0.298 to 0.333 with score PSI 0.046: stable distribution, meaningful level shift, exactly what monitoring should catch.

## Limitations

1,000 rows from 1970s German Credit; no reject inference, no time split, no bureau data. Results are about method, not a deployable PD model. Probabilities from resampled models need recalibration before any expected-loss use.

## Reproduce

```bash
pip install -r requirements.txt
python src/revisit.py   # writes results/*.csv, summary.json, figure
pytest -q
```

Data is downloaded from the Giskard examples repository; the script records a checksum of the frame it used in `results/summary.json`.

## Layout

- `notebooks/2023-original/` - untouched 2023 EDA, base and augmented notebooks
- `src/revisit.py` - 2026 cross-validated revisit, slices, IV, drift, figures
- `results/` - CV summary, out-of-fold metrics, slice metrics, IV, summary
- `reports/eda_profiling_report.html` - 2023 ydata profiling report
- `tests/` - feature engineering and metric sanity tests

**Stack:** Python, scikit-learn, imbalanced-learn, category-encoders, pandas

## Assigned-task response, exactly as briefed (`src/assigned_task.py`)

60/20/20 train/validation/test. Two slice-focused, domain-driven augmentation techniques applied to training data only, same logistic regression retrained, selection once on validation, test touched once:

- **A, slice-targeted jittered resampling:** defaults in the four weak slices resampled, amount perturbed +-15%, duration snapped to common tenors, age +-3.
- **B, conditional synthetic generation:** new default applicants sampled from weak-slice default distributions, rejected if domain constraints fail.

Validation PR AUC: base 0.640, A 0.625, B 0.644, A+B 0.636, so B was selected. Held-out test: base recall 0.600 / precision 0.692 / PR AUC 0.708; B recall 0.750 / precision 0.634 / PR AUC 0.689. Slice recall on test, base to B: duration 36m 0.571 to 1.000, account under 0 DM 0.769 to 0.885. Honest reading: augmentation buys slice recall at a precision and ranking cost; it does not create new signal.

Explainability (`results/explainability_*.csv`): strongest risk drivers are purpose Other (odds ratio 2.77), new car (1.95) and account under 0 DM (1.92); permutation importance ranks account_check_status first (AUC drop 0.096).

Giskard scan of the base model (`results/giskard_scan_report.html`, giskard 2.19.1): 15 issues, worst slices savings 500-1000 DM and unknown savings (balanced accuracy about 34% below global), no checking account, and sex female. This is the automated version of the brief's AI Inspector hint: wrap model and dataset, scan, augment the slices it surfaces, re-scan.

```bash
pip install "giskard==2.19.1" importlib-metadata
python src/assigned_task.py
```
