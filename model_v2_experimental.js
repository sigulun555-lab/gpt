'use strict';

const normalizeCompetition = value => {
  const raw = String(value || '').trim().toUpperCase();
  return /^[123]$/.test(raw) ? 'J' + raw : raw || null;
};

function createCanonicalizer(aliases = {}) {
  return name => {
    const key = String(name || '').normalize('NFKC').trim();
    return aliases[key] || key;
  };
}

const avg = values => values.length
  ? values.reduce((sum, value) => sum + value, 0) / values.length
  : 1.25;
const clamp = (value, min = 0.15, max = 3.5) => Math.max(min, Math.min(max, value));

function poisson(lambda, goals) {
  let probability = Math.exp(-lambda);
  for (let i = 1; i <= goals; i++) probability *= lambda / i;
  return probability;
}

function goalProbabilities(lambda) {
  const p0 = poisson(lambda, 0);
  const p1 = poisson(lambda, 1);
  const p2 = poisson(lambda, 2);
  return [p0, p1, p2, Math.max(0, 1 - p0 - p1 - p2)];
}

function oneXTwoProbabilities(homeLambda, awayLambda) {
  let home = 0, draw = 0, away = 0;
  for (let homeGoals = 0; homeGoals <= 10; homeGoals++) {
    for (let awayGoals = 0; awayGoals <= 10; awayGoals++) {
      const probability = poisson(homeLambda, homeGoals) * poisson(awayLambda, awayGoals);
      if (homeGoals > awayGoals) home += probability;
      else if (homeGoals === awayGoals) draw += probability;
      else away += probability;
    }
  }
  const total = home + draw + away;
  return { '1': home / total, '0': draw / total, '2': away / total };
}

function predictV2(history, fixture, options = {}) {
  if (!Array.isArray(history)) throw new TypeError('history must be an array');
  if (!fixture || !fixture.date || !fixture.home || !fixture.away) {
    throw new TypeError('fixture requires date, home, and away');
  }

  const window = options.window === undefined ? 8 : Number(options.window);
  const k = options.k === undefined ? 12 : Number(options.k);
  const competitionAware = options.competitionAware !== false;
  if (!Number.isInteger(window) || window < 1) throw new RangeError('window must be a positive integer');
  if (!Number.isFinite(k) || k < 0) throw new RangeError('k must be a non-negative finite number');

  const aliases = options.aliases || {};
  const canonical = createCanonicalizer(aliases);
  const prior = history
    .filter(match => match.date < fixture.date &&
      Number.isFinite(match.home_goals) && Number.isFinite(match.away_goals))
    .slice()
    .sort((a, b) => a.date.localeCompare(b.date));

  let targetCompetition = competitionAware ? normalizeCompetition(fixture.competition) : null;
  if (competitionAware && !targetCompetition) {
    const latestCompetition = team => {
      const name = canonical(team);
      const latest = prior.filter(match =>
        canonical(match.home) === name || canonical(match.away) === name
      ).at(-1);
      return latest ? normalizeCompetition(latest.competition) : null;
    };
    const homeCompetition = latestCompetition(fixture.home);
    const awayCompetition = latestCompetition(fixture.away);
    if (homeCompetition && homeCompetition === awayCompetition) targetCompetition = homeCompetition;
  }

  let leagueRows = targetCompetition
    ? prior.filter(match => normalizeCompetition(match.competition) === targetCompetition)
    : prior;
  let competitionUsed = targetCompetition;
  let competitionFallback = false;
  if (targetCompetition && leagueRows.length === 0) {
    leagueRows = prior;
    competitionUsed = null;
    competitionFallback = true;
  }

  const leagueHome = avg(leagueRows.map(match => match.home_goals));
  const leagueAway = avg(leagueRows.map(match => match.away_goals));
  const sharedBase = Math.max(0.2, (leagueHome + leagueAway) / 2);

  const teamStats = team => {
    const target = canonical(team);
    const played = leagueRows
      .filter(match => canonical(match.home) === target || canonical(match.away) === target)
      .slice(-window);
    if (!played.length) {
      return { attack: 1, defense: 1, rawAttack: 1, rawDefense: 1, matches: 0, weight: 0 };
    }

    const goalsFor = played.map(match =>
      canonical(match.home) === target ? match.home_goals : match.away_goals
    );
    const goalsAgainst = played.map(match =>
      canonical(match.home) === target ? match.away_goals : match.home_goals
    );
    const rawAttack = avg(goalsFor) / sharedBase;
    const rawDefense = avg(goalsAgainst) / sharedBase;
    const weight = k === 0 ? 1 : played.length / (played.length + k);

    return {
      attack: 1 + (rawAttack - 1) * weight,
      defense: 1 + (rawDefense - 1) * weight,
      rawAttack,
      rawDefense,
      matches: played.length,
      weight
    };
  };

  const home = teamStats(fixture.home);
  const away = teamStats(fixture.away);
  const homeExpectedGoals = clamp(leagueHome * home.attack * away.defense);
  const awayExpectedGoals = clamp(leagueAway * away.attack * home.defense);

  return {
    probabilities: oneXTwoProbabilities(homeExpectedGoals, awayExpectedGoals),
    homeGoalProbabilities: goalProbabilities(homeExpectedGoals),
    awayGoalProbabilities: goalProbabilities(awayExpectedGoals),
    homeExpectedGoals,
    awayExpectedGoals,
    historyHomeMatches: home.matches,
    historyAwayMatches: away.matches,
    homeTeamStats: home,
    awayTeamStats: away,
    competitionUsed,
    competitionFallback,
    window,
    shrinkageK: k,
    method: 'Research-only competition-aware Poisson with pseudo-count shrinkage; strictly earlier results only'
  };
}

module.exports = { predictV2, normalizeCompetition, goalProbabilities };
