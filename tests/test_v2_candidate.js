'use strict';

const assert = require('node:assert/strict');
const { predict } = require('../model.js');
const { predictV2 } = require('../model_v2_experimental.js');

const aliases = {
  'Ｃ大阪': 'セレッソ大阪',
  'C大阪': 'セレッソ大阪',
  'セレッソ大阪': 'セレッソ大阪',
  '柏': '柏レイソル',
  '柏レイソル': '柏レイソル'
};
const history = [
  { date: '2026-01-01', competition: 'J1', home: 'C大阪', away: '柏', home_goals: 2, away_goals: 0 },
  { date: '2026-01-08', competition: 'J1', home: '柏レイソル', away: 'セレッソ大阪', home_goals: 1, away_goals: 1 },
  { date: '2026-01-15', competition: 'J1', home: 'C大阪', away: '柏', home_goals: 3, away_goals: 1 },
  { date: '2026-01-22', competition: 'J1', home: '柏', away: 'C大阪', home_goals: 0, away_goals: 2 },
  { date: '2026-01-05', competition: 'J2', home: 'C大阪', away: '柏', home_goals: 8, away_goals: 0 }
].sort((a, b) => a.date.localeCompare(b.date));
const fixture = { date: '2026-02-01', competition: 'J1', home: 'Ｃ大阪', away: '柏レイソル' };

const v2 = predictV2(history, fixture, { aliases, competitionAware: true, window: 8, k: 12 });
for (const probabilities of [v2.homeGoalProbabilities, v2.awayGoalProbabilities]) {
  assert.equal(probabilities.length, 4);
  assert.ok(probabilities.every(value => Number.isFinite(value) && value >= 0 && value <= 1));
  assert.ok(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
}
assert.ok(Math.abs(Object.values(v2.probabilities).reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
assert.equal(v2.competitionUsed, 'J1');
assert.equal(v2.historyHomeMatches, 4);
assert.equal(v2.historyAwayMatches, 4);

// The default candidate mode matches the pooled baseline selected by the holdout benchmark.
const defaultCandidate = predictV2(history, fixture, { aliases, window: 8, k: 12 });
const explicitPooled = predictV2(history, fixture, { aliases, competitionAware: false, window: 8, k: 12 });
assert.deepEqual(defaultCandidate.homeGoalProbabilities, explicitPooled.homeGoalProbabilities);
assert.deepEqual(defaultCandidate.awayGoalProbabilities, explicitPooled.awayGoalProbabilities);

// A different-competition score must not contaminate a J1 prediction.
const withoutJ2 = history.filter(match => match.competition === 'J1');
const isolated = predictV2(withoutJ2, fixture, { aliases, competitionAware: true, window: 8, k: 12 });
assert.deepEqual(v2.homeGoalProbabilities, isolated.homeGoalProbabilities);
assert.deepEqual(v2.awayGoalProbabilities, isolated.awayGoalProbabilities);

// Same-day and future scores must never leak into the target prediction.
const withLaterRows = [
  ...history,
  { date: '2026-02-01', competition: 'J1', home: 'C大阪', away: '柏', home_goals: 99, away_goals: 99 },
  { date: '2026-03-01', competition: 'J1', home: 'C大阪', away: '柏', home_goals: 88, away_goals: 88 }
];
const noLeak = predictV2(withLaterRows, fixture, { aliases, competitionAware: true, window: 8, k: 12 });
assert.deepEqual(noLeak.homeGoalProbabilities, v2.homeGoalProbabilities);
assert.deepEqual(noLeak.awayGoalProbabilities, v2.awayGoalProbabilities);

// With competition filtering disabled and k=0, the candidate must match V1.
const v1Fixture = { date: '2026-02-01', home: 'Ｃ大阪', away: '柏レイソル' };
const v1 = predict(history, v1Fixture);
const legacyEquivalent = predictV2(history, v1Fixture, {
  aliases, competitionAware: false, window: 12, k: 0
});
assert.deepEqual(legacyEquivalent.homeGoalProbabilities, v1.homeGoalProbabilities);
assert.deepEqual(legacyEquivalent.awayGoalProbabilities, v1.awayGoalProbabilities);
assert.deepEqual(legacyEquivalent.probabilities, v1.probabilities);

// Invalid configuration fails closed.
assert.throws(() => predictV2(history, fixture, { aliases, window: 0 }), RangeError);
assert.throws(() => predictV2(history, fixture, { aliases, k: -1 }), RangeError);

console.log('PASS V2 candidate: normalization, competition isolation, no leakage, V1 parity, and option guards');
