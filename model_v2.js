'use strict';

// GPT toto V2: regularized attack/defence Poisson model.
// Research-only. It deliberately has no market-odds input.
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const canonicalizer = aliases => name => {
  const key = String(name || '').normalize('NFKC').trim();
  return aliases[key] || key;
};
const finiteGoals = m => Number.isFinite(m.home_goals) && Number.isFinite(m.away_goals);

function poissonBins(lambda) {
  const p0 = Math.exp(-lambda);
  const p1 = p0 * lambda;
  const p2 = p1 * lambda / 2;
  return [p0, p1, p2, Math.max(0, 1 - p0 - p1 - p2)];
}
function outcomeProbabilities(homeLambda, awayLambda, maxGoals = 12) {
  const fact = [1];
  for (let i = 1; i <= maxGoals; i++) fact[i] = fact[i - 1] * i;
  const hp = Array.from({length:maxGoals + 1}, (_,g)=>Math.exp(-homeLambda)*homeLambda**g/fact[g]);
  const ap = Array.from({length:maxGoals + 1}, (_,g)=>Math.exp(-awayLambda)*awayLambda**g/fact[g]);
  let h=0,d=0,a=0;
  for(let i=0;i<=maxGoals;i++) for(let j=0;j<=maxGoals;j++) {
    const p=hp[i]*ap[j];
    if(i>j) h+=p; else if(i===j) d+=p; else a+=p;
  }
  const total=h+d+a;
  return {'1':h/total,'0':d/total,'2':a/total};
}

// Fit a Poisson log-linear model with L2 shrinkage on team attack/defence.
// AdaGrad is used to keep the implementation dependency-free and reproducible.
function fit(prior, options = {}) {
  const penalty = options.penalty === undefined ? 30 : Number(options.penalty);
  const iterations = options.iterations === undefined ? 1800 : Number(options.iterations);
  const learningRate = options.learningRate === undefined ? 0.06 : Number(options.learningRate);
  if (!Number.isFinite(penalty) || penalty < 0) throw new RangeError('penalty must be non-negative');
  if (!Number.isInteger(iterations) || iterations < 1) throw new RangeError('iterations must be positive');
  if (!Number.isFinite(learningRate) || learningRate <= 0) throw new RangeError('learningRate must be positive');

  const teams=[...new Set(prior.flatMap(m=>[m.home,m.away]))].sort();
  if(!teams.length) return {params:null,index:{},teams:[],fit:{success:true,iterations:0,trainingMatches:0}};
  const index=Object.fromEntries(teams.map((t,i)=>[t,i]));
  const n=teams.length, dim=2+2*n, muIndex=2*n, homeIndex=muIndex+1;
  const x=Array(dim).fill(0), accum=Array(dim).fill(1e-8);
  const totalGoals=prior.reduce((s,m)=>s+m.home_goals+m.away_goals,0);
  x[muIndex]=Math.log(Math.max(0.1,totalGoals/(2*prior.length)));
  x[homeIndex]=0.08;
  let lastLoss=Infinity, gradNorm=Infinity, step=0;

  for(let it=0;it<iterations;it++) {
    const g=Array(dim).fill(0);
    let loss=0;
    for(const m of prior) {
      const hi=index[m.home], ai=index[m.away];
      const etaH=clamp(x[muIndex]+x[homeIndex]+x[hi]-x[n+ai],-12,12);
      const etaA=clamp(x[muIndex]+x[ai]-x[n+hi],-12,12);
      const lh=Math.exp(etaH), la=Math.exp(etaA);
      loss += lh-m.home_goals*etaH + la-m.away_goals*etaA;
      const eh=lh-m.home_goals, ea=la-m.away_goals;
      g[hi]+=eh; g[n+ai]-=eh; g[ai]+=ea; g[n+hi]-=ea;
      g[muIndex]+=eh+ea; g[homeIndex]+=eh;
    }
    // Average likelihood and scale the penalty by sample size.
    for(let j=0;j<2*n;j++) {
      loss += penalty*x[j]*x[j];
      g[j] += 2*penalty*x[j];
    }
    loss /= prior.length;
    for(let j=0;j<dim;j++) g[j]/=prior.length;
    gradNorm=Math.sqrt(g.reduce((s,v)=>s+v*v,0));
    if(!Number.isFinite(loss)||!Number.isFinite(gradNorm)) throw new Error('non-finite optimizer state');
    if(Math.abs(lastLoss-loss)<1e-11 && gradNorm<1e-5) {step=it+1;break;}
    lastLoss=loss;
    for(let j=0;j<dim;j++) {
      accum[j]+=g[j]*g[j];
      x[j]-=learningRate*g[j]/Math.sqrt(accum[j]);
    }
    step=it+1;
  }
  return {params:x,index,teams,fit:{success:true,iterations:step,trainingMatches:prior.length,objective:lastLoss,gradientNorm,penalty}};
}

function predictV2(history, fixture, options = {}) {
  if(!Array.isArray(history)) throw new TypeError('history must be an array');
  if(!fixture||!fixture.date||!fixture.home||!fixture.away) throw new TypeError('fixture requires date, home and away');
  const canonical=canonicalizer(options.aliases||{});
  const home=canonical(fixture.home), away=canonical(fixture.away);
  const prior=history.filter(m=>m&&typeof m.date==='string'&&m.date<fixture.date&&
    finiteGoals(m)&&m.home&&m.away)
    .map(m=>({...m,home:canonical(m.home),away:canonical(m.away)}))
    .sort((a,b)=>a.date.localeCompare(b.date));
  const fitted=fit(prior,options);
  let homeLambda=1.25,awayLambda=1.25;
  if(fitted.params) {
    const p=fitted.params, n=fitted.teams.length, idx=fitted.index;
    const ah=home in idx?p[idx[home]]:0, dh=home in idx?p[n+idx[home]]:0;
    const aa=away in idx?p[idx[away]]:0, da=away in idx?p[n+idx[away]]:0;
    homeLambda=Math.exp(clamp(p[2*n]+p[2*n+1]+ah-da,-4,2));
    awayLambda=Math.exp(clamp(p[2*n]+aa-dh,-4,2));
  }
  const homeGoalProbabilities=poissonBins(homeLambda), awayGoalProbabilities=poissonBins(awayLambda);
  return {
    probabilities:outcomeProbabilities(homeLambda,awayLambda),
    homeGoalProbabilities,awayGoalProbabilities,
    homeExpectedGoals:homeLambda,awayExpectedGoals:awayLambda,
    trainingMatches:prior.length,trainingThrough:prior.length?prior[prior.length-1].date:null,
    homeTeamSeen:home in fitted.index,awayTeamSeen:away in fitted.index,
    optimizer:fitted.fit,model:'GPT toto V2 regularized Poisson MLE; no market inputs; strictly prior dates only'
  };
}

module.exports={predictV2,fit,poissonBins,outcomeProbabilities};
