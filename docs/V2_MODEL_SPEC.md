# GPT toto V2 model specification

## Decision and boundary
V2 is a research-only independent model. It does not read market odds, bookmaker prices, or existing prediction probabilities. It does not replace `model.js`, alter scheduled Actions, overwrite `data/predictions.json`, or write prediction ledgers.

## Model
- Poisson log-linear scoring model with a global scoring intercept and home advantage.
- Team attack and defence effects are estimated jointly.
- L2 regularization shrinks team effects toward neutral strength.
- 1/X/2 probabilities and 0/1/2/3+ team-goal probabilities are derived from the same fitted scoring rates.
- Unknown teams receive neutral team effects.
- Only results with `match.date < fixture.date` are eligible. Same-day matches are excluded, even if kickoff times differ.
- No market input is accepted by the prediction API.

## Initial research defaults
- L2 penalty: 30
- Optimizer: dependency-free AdaGrad
- Iterations: 1,800
- Learning rate: 0.06

These are initial engineering defaults, not production-calibrated hyperparameters. They must be selected inside nested chronological validation, not tuned against the final holdout.

## Required validation before production
1. Verify team aliases and 2025/2026 source coverage.
2. Nested expanding-window validation for both 1X2 and GOAL3.
3. Compare with V1, league-mean Poisson, empirical frequency, and market baseline as a separately measured comparator (never an input).
4. Report Brier, LogLoss, accuracy, calibration and date-block uncertainty.
5. Shadow predictions with immutable pre-deadline snapshots before any production switch.

## Safety
This branch is research-only. No production code or live prediction data is changed.
