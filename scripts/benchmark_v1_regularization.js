'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { predict: predictV1 } = require('../model.js');
const { predictV2 } = require('../model_v2_experimental.js');

const ROOT = path.resolve(__dirname, '..');
const history = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'history.json'), 'utf8')).history
  .filter(match => match.date && Number.isFinite(match.home_goals) && Number.isFinite(match.away_goals))
  .slice()
  .sort((a, b) => a.date.localeCompare(b.date));
const aliases = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'team_aliases.json'), 'utf8')).aliases || {};

const K_VALUES = [0, 2, 4, 6, 8, 10, 12, 16, 20, 30, 50];
const WINDOWS = [8, 12, 16];
const COMPETITION_MODES = [false, true];
const GOAL_BIN = goals => Math.min(3, Math.max(0, Math.floor(goals)));
const outcome1X2 = match => match.home_goals > match.away_goals ? '1'
  : match.home_goals === match.away_goals ? '0' : '2';

function score1X2(rows, predict) {
  let correct = 0, brier = 0, logloss = 0;
  for (const match of rows) {
    const probabilities = predict(match).probabilities;
    const actual = outcome1X2(match);
    const keys = ['1', '0', '2'];
    const predicted = keys.reduce((best, key) =>
      probabilities[key] > probabilities[best] ? key : best, keys[0]);
    if (predicted === actual) correct++;
    for (const key of keys) {
      brier += (probabilities[key] - (key === actual ? 1 : 0)) ** 2;
    }
    logloss -= Math.log(Math.max(1e-12, probabilities[actual]));
  }
  const n = rows.length;
  return { matches: n, accuracy: n ? correct / n : null,
    brier: n ? brier / n : null, logloss: n ? logloss / n : null };
}

function scoreGoal3(rows, predict) {
  let correct = 0, brier = 0, logloss = 0, exactBoth = 0, targets = 0;
  for (const match of rows) {
    const prediction = predict(match);
    const probabilities = [prediction.homeGoalProbabilities, prediction.awayGoalProbabilities];
    const actuals = [GOAL_BIN(match.home_goals), GOAL_BIN(match.away_goals)];
    let bothCorrect = true;
    for (let side = 0; side < 2; side++) {
      const vector = probabilities[side];
      const actual = actuals[side];
      const predicted = vector.indexOf(Math.max(...vector));
      if (predicted === actual) correct++;
      else bothCorrect = false;
      for (let bin = 0; bin < 4; bin++) {
        brier += (vector[bin] - (bin === actual ? 1 : 0)) ** 2;
      }
      logloss -= Math.log(Math.max(1e-12, vector[actual]));
      targets++;
    }
    if (bothCorrect) exactBoth++;
  }
  return {
    matches: rows.length,
    targets,
    accuracy: targets ? correct / targets : null,
    brier: targets ? brier / targets : null,
    logloss: targets ? logloss / targets : null,
    exactBothSidesAccuracy: rows.length ? exactBoth / rows.length : null
  };
}

function frequency1X2(match) {
  const prior = history.filter(row => row.date < match.date);
  const counts = [1, 1, 1];
  for (const row of prior) {
    const index = row.home_goals > row.away_goals ? 0 : row.home_goals === row.away_goals ? 1 : 2;
    counts[index]++;
  }
  const total = counts.reduce((sum, value) => sum + value, 0);
  const vector = counts.map(value => value / total);
  return { probabilities: { '1': vector[0], '0': vector[1], '2': vector[2] } };
}

function frequencyGoal3(match) {
  const prior = history.filter(row => row.date < match.date);
  const make = field => {
    const counts = [1, 1, 1, 1];
    for (const row of prior) counts[GOAL_BIN(row[field])]++;
    const total = counts.reduce((sum, value) => sum + value, 0);
    return counts.map(value => value / total);
  };
  return { homeGoalProbabilities: make('home_goals'), awayGoalProbabilities: make('away_goals') };
}

function candidateOptions(options) {
  return {
    window: options.window,
    k: options.k,
    competitionAware: options.competitionAware,
    aliases
  };
}

function tune(rows, score) {
  const candidates = [];
  for (const competitionAware of COMPETITION_MODES) {
    for (const k of K_VALUES) {
      for (const window of WINDOWS) {
        const options = { competitionAware, k, window };
        const metrics = score(rows, match => predictV2(history, match, candidateOptions(options)));
        candidates.push({ ...options, training: metrics });
      }
    }
  }
  candidates.sort((a, b) =>
    a.training.brier - b.training.brier ||
    a.training.logloss - b.training.logloss ||
    Number(b.competitionAware) - Number(a.competitionAware) ||
    a.k - b.k || a.window - b.window
  );
  return { selected: candidates[0], topCandidates: candidates.slice(0, 5) };
}

function runBenchmark() {
  if (history.length < 100) throw new Error('Insufficient historical rows for the benchmark');
  const dates = [...new Set(history.map(match => match.date))].sort();
  const cutDate = dates[Math.floor(dates.length * 0.70)];
  const training = history.filter(match => match.date < cutDate);
  const holdout = history.filter(match => match.date >= cutDate);
  if (!training.length || !holdout.length) throw new Error('Temporal split produced an empty partition');

  const oneX2Tuning = tune(training, score1X2);
  const goal3Tuning = tune(training, scoreGoal3);
  const oneX2Options = candidateOptions(oneX2Tuning.selected);
  const goal3Options = candidateOptions(goal3Tuning.selected);

  return {
    protocol: 'Chronological date split: first 70% of unique dates for tuning, final 30% untouched holdout; every prediction trains only on matches with date strictly earlier than the target date; candidate selected by training Brier, then Log Loss',
    history: {
      rows: history.length,
      firstDate: history[0].date,
      lastDate: history[history.length - 1].date,
      uniqueDates: dates.length,
      trainingRows: training.length,
      trainingEndDate: training[training.length - 1].date,
      holdoutRows: holdout.length,
      holdoutStartDate: holdout[0].date,
      source: 'data/history.json; community-maintained J.League CSV mirror; not an official results feed'
    },
    oneX2: {
      selectedOptions: oneX2Tuning.selected,
      topTrainingCandidates: oneX2Tuning.topCandidates,
      holdout: {
        candidate: score1X2(holdout, match => predictV2(history, match, oneX2Options)),
        currentV1: score1X2(holdout, match => predictV1(history, match)),
        frequencyBaseline: score1X2(holdout, frequency1X2)
      }
    },
    goal3: {
      selectedOptions: goal3Tuning.selected,
      topTrainingCandidates: goal3Tuning.topCandidates,
      holdout: {
        candidate: scoreGoal3(holdout, match => predictV2(history, match, goal3Options)),
        currentV1: scoreGoal3(holdout, match => predictV1(history, match)),
        frequencyBaseline: scoreGoal3(holdout, frequencyGoal3)
      }
    },
    safety: 'Research only. This script does not write predictions, alter model.js, or activate the candidate in the scheduled pipeline.'
  };
}

if (require.main === module) {
  process.stdout.write(JSON.stringify(runBenchmark(), null, 2) + '\n');
}

module.exports = { runBenchmark };
