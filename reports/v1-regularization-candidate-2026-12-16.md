# GPT V1 audit and isolated regularization candidate

Date: 2026-12-16

## Decision

**Do not replace the live V1 yet.** This branch adds an isolated research candidate and a reproducible benchmark only. It does not modify model.js, scripts/auto_pipeline.js, data/predictions.json, saved prediction logs, or the scheduled production workflow.

The current V1 team-adjustment model is materially overfitting the short team-form sample. A pseudo-count shrinkage candidate improves probability quality on a later untouched date block, but the available history is short and comes from a community-maintained mirror. The result is promising, not production approval.

## Current V1 diagnosis

The current model.js estimates team attack and defence ratios from each team's last 12 matches and applies the raw ratios directly:

- attack = team goals-for average / shared league average
- defence = team goals-against average / shared league average
- lambda_home = league_home * home_attack * away_defence
- lambda_away = league_away * away_attack * home_defence

There is no shrinkage toward neutral team strength and the league scoring baseline pools J1, J2, and J3 together.

Reproducing the checked-in GOAL3 walk-forward audit over 594 matches / 1,188 team-goal targets gives:

| Model | Brier (lower better) | Log Loss (lower better) | Accuracy |
|---|---:|---:|---:|
| Current team-adjusted Poisson | 0.79658 | 1.53269 | 29.63% |
| League-mean Poisson | 0.75051 | 1.39323 | 33.50% |
| Empirical Laplace baseline | 0.74240 | 1.36940 | 32.49% |

This is a strong warning that the raw team multipliers are too aggressive on the available sample. The current code's own baseline comparison shows the team-adjusted model behind simpler baselines on Brier and Log Loss.

## Why identical probability vectors can occur

The round 1680 GOAL2 collision is reproducible from the checked-in history and current model.js:

| Fixture/team | Team attack | Opponent defence | Resulting home lambda |
|---|---:|---:|---:|
| 鹿島 vs 町田 | 1.2367270456 | 0.4946908182 | 0.8981269904 |
| G大阪 vs 柏 | 0.6183635228 | 0.9893816365 | 0.8981269904 |

Both teams use 12 prior matches; neither calculation uses the no-history fallback. The two multiplier products happen to be equal, so the Poisson probability vectors are equal. This demonstrates a structural collision in the multiplicative model, not proof of copied market probabilities or a data-join bug. The appropriate response is regularization and stronger validation, not artificial random noise to force different probabilities.

The saved GOAL3 ledger also contains an older cross-match collision in round 1671 (鹿島 and C大阪 away, lambda approximately 1.14195665) across three snapshots. Later round-1671 snapshots no longer show that cross-team collision. Revisions must therefore be distinguished from distinct forecast identities.

## Candidate

model_v2_experimental.js is isolated from production and exposes predictV2().

- Uses a pseudo-count shrinkage weight n / (n + k) to pull team attack/defence estimates toward neutral strength.
- Supports a competition-specific baseline when the fixture competition is known or can be inferred from both teams' latest prior competition.
- Uses only matches with dates strictly earlier than the target date.
- Preserves the existing Poisson score distribution and derives both 1/X/2 and 0/1/2/3+ goal probabilities from the same lambdas.
- Returns trace metadata, including the competition used, history sample sizes, raw ratios, shrinkage weights, and expected goals.

The candidate does not alter the production predict() function.

## Frozen temporal benchmark

Protocol:

- Source: current data/history.json, 594 scored matches from 2026-08-07 through 2026-12-09.
- 52 distinct match dates.
- First 70% of distinct dates used for parameter selection; final 30% held out untouched.
- Training: 410 matches through 2026-11-01.
- Holdout: 184 matches from 2026-11-03 onward.
- Candidate grid: competition-aware on/off, k in 0/2/4/6/8/10/12/16/20/30/50, and windows of 8/12/16 matches.
- Parameters selected separately for 1X2 and GOAL3 using training Brier, with Log Loss as tie-breaker.
- Every scored fixture is predicted using only earlier dates; all matches on the target date are excluded from training.

### 1X2 holdout

The training-only selection chose competitionAware=false, k=16, window=8.

| Model | Accuracy | Brier | Log Loss |
|---|---:|---:|---:|
| V2 regularized candidate | 46.74% | 0.62477 | 1.03986 |
| Current V1 | 46.74% | 0.65177 | 1.07919 |
| Laplace outcome-frequency baseline | 43.48% | 0.64603 | 1.06660 |

Top-pick accuracy is unchanged versus current V1; Brier and Log Loss improve.

### GOAL3 holdout

The training-only selection chose competitionAware=false, k=12, window=8.

| Model | Accuracy per team target | Brier | Log Loss | Both sides exact per match |
|---|---:|---:|---:|---:|
| V2 regularized candidate | 40.49% | 0.71354 | 1.30971 | 16.30% |
| Current V1 | 32.07% | 0.73381 | 1.35841 | 11.96% |
| Empirical Laplace baseline | 38.32% | 0.72116 | 1.32754 | 10.87% |

The GOAL3 candidate improves all four reported metrics on this holdout. These are point estimates on 184 matches, not a statistical guarantee.

## Limitations and next validation

1. The checked-in history covers only part of one season and is sourced from a community-maintained CSV mirror, not an official results feed.
2. The parameter grid was selected on one 70/30 temporal split. A nested expanding-window evaluation and date-block uncertainty estimates are still required.
3. The best setting differs between 1X2 and GOAL3. Do not force a single universal k or competition mode.
4. Home/away-specific rates, Dixon-Coles dependence, injuries, suspensions, and lineup information are not included in this candidate.
5. No evidence here establishes improved toto payout, long-run return, or prospective hit rate.

## Test and safety coverage

The new regression test checks:

- probability normalization and valid goal bins;
- competition isolation;
- strict same-day/future leakage prevention;
- exact V1 parity when competition filtering is disabled and k=0, window=12;
- invalid option rejection.

A dedicated pull-request workflow runs these tests and reproduces the temporal benchmark. No production predictions or model settings are changed by this branch.
